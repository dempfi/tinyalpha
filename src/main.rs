use anyhow::{Result, bail};
use clap::{Parser, ValueEnum};
use image::{
    DynamicImage, GenericImageView, GrayImage, ImageBuffer, Luma, Rgba, RgbaImage, imageops,
};
use std::{
    collections::HashMap,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
};

#[derive(Parser, Debug)]
#[command(name = "alpha", version, about = "Tiny PNG → Alpha (.a4) converter")]
struct Cli {
    /// Input PNG file
    #[arg(long = "input", short = 'i')]
    input: Option<PathBuf>,
    /// Output kind (alpha-only or palette+alpha)
    #[arg(long = "kind", short = 'k', value_enum)]
    kind: Option<Kind>,
    /// Output file (will end with .a4 unless already provided)
    #[arg(short, long)]
    output: PathBuf,
}

#[derive(Copy, Clone, Debug, ValueEnum, PartialEq, Eq)]
enum Kind {
    Alpha,   // 2 px/byte, nibbles are 4-bit grayscale after flatten-over-black
    Palette, // palette (32B of 16×RGB565) + 1 byte/px (hi=index, lo=alpha4)
}

/* ---------- tiny shared bits ---------- */

#[inline]
fn write_header(buf: &mut Vec<u8>, w: u32, h: u32, kind: Kind) -> Result<()> {
    if w > 1023 || h > 1023 {
        bail!("dimensions exceed 10-bit limit (1023): {}x{}", w, h);
    }
    let k = match kind {
        Kind::Alpha => 0u32,
        Kind::Palette => 1u32,
    } & 0b11;
    let hdr: u32 = (w & 0x03FF) | ((h & 0x03FF) << 10) | (k << 20);
    buf.extend_from_slice(&[
        (hdr & 0xFF) as u8,
        ((hdr >> 8) & 0xFF) as u8,
        ((hdr >> 16) & 0xFF) as u8,
    ]);
    Ok(())
}

#[inline]
fn alpha8_to4(v: u8) -> u8 {
    ((v as u16 * 15 + 127) / 255) as u8
}

/* ---------- ensure .a4 output ---------- */

fn ensure_a4_suffix(path: &Path) -> PathBuf {
    if path
        .extension()
        .map(|e| e.eq_ignore_ascii_case("a4"))
        .unwrap_or(false)
    {
        path.to_path_buf()
    } else {
        let mut os = path.as_os_str().to_owned();
        os.push(".a4");
        PathBuf::from(os)
    }
}

/* ---------- PALETTE utils (compact) ---------- */

#[inline]
fn rgb888_to_rgb565(r: u8, g: u8, b: u8) -> u16 {
    (((r as u16 & 0xF8) << 8) | ((g as u16 & 0xFC) << 3) | ((b as u16) >> 3)) as u16
}

#[inline]
fn rgb565_to_rgb888(c: u16) -> (u8, u8, u8) {
    let r5 = ((c >> 11) & 0x1F) as u8;
    let g6 = ((c >> 5) & 0x3F) as u8;
    let b5 = (c & 0x1F) as u8;
    let r = (r5 << 3) | (r5 >> 2);
    let g = (g6 << 2) | (g6 >> 4);
    let b = (b5 << 3) | (b5 >> 2);
    (r, g, b)
}

fn build_palette565(rgba: &[u8]) -> ([u16; 16], usize) {
    let mut hist: HashMap<u16, u32> = HashMap::new();
    for px in rgba.chunks_exact(4) {
        *hist
            .entry(rgb888_to_rgb565(px[0], px[1], px[2]))
            .or_insert(0) += 1;
    }
    let mut v: Vec<(u16, u32)> = hist.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    let uniq = v.len();
    let mut pal = [0u16; 16];
    if uniq == 0 {
        return (pal, 0);
    }
    let take = v.len().min(16);
    for i in 0..take {
        pal[i] = v[i].0;
    }
    for i in take..16 {
        pal[i] = pal[take - 1];
    }
    (pal, uniq)
}

#[inline]
fn nearest_idx(r: u8, g: u8, b: u8, pal: &[u16; 16]) -> (u8, u32) {
    let mut best = (0u8, u32::MAX);
    for (i, &c) in pal.iter().enumerate() {
        let (pr, pg, pb) = rgb565_to_rgb888(c);
        let d = {
            let dr = pr as i32 - r as i32;
            let dg = pg as i32 - g as i32;
            let db = pb as i32 - b as i32;
            (dr * dr + dg * dg + db * db) as u32
        };
        if d < best.1 {
            best = (i as u8, d);
            if d == 0 {
                break;
            }
        }
    }
    best
}

/* ---------- ALPHA pipeline (ordered & minimal) ---------- */

fn flatten_over_black_to_gray(rgba: &RgbaImage) -> GrayImage {
    let (w, h) = (rgba.width(), rgba.height());
    let mut black: RgbaImage = ImageBuffer::from_pixel(w, h, Rgba([0, 0, 0, 255]));
    imageops::overlay(&mut black, rgba, 0, 0); // proper alpha blend
    DynamicImage::ImageRgba8(black).grayscale().into_luma8()
}

fn crop_nonblack(gray: &GrayImage) -> (GrayImage, u32, u32, Option<(u32, u32, u32, u32)>) {
    let (w, h) = (gray.width(), gray.height());
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
    for y in 0..h {
        for x in 0..w {
            if gray.get_pixel(x, y)[0] != 0 {
                if x < min_x {
                    min_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if x > max_x {
                    max_x = x;
                }
                if y > max_y {
                    max_y = y;
                }
            }
        }
    }
    if min_x <= max_x && min_y <= max_y {
        let nw = max_x - min_x + 1;
        let nh = max_y - min_y + 1;
        let cropped = imageops::crop_imm(gray, min_x, min_y, nw, nh).to_image();
        (cropped, nw, nh, Some((min_x, min_y, max_x, max_y)))
    } else {
        (gray.clone(), w, h, None)
    }
}

fn encode_alpha(rgba: RgbaImage, orig_w: u32, orig_h: u32) -> (Vec<u8>, u32, u32) {
    let gray = flatten_over_black_to_gray(&rgba);
    let (trim, w, h, bounds) = crop_nonblack(&gray);

    match bounds {
        Some((x0, y0, x1, y1)) if (w, h) != (orig_w, orig_h) => {
            eprintln!(
                "[alpha] cropped {}x{} -> {}x{} @ x={}..{}, y={}..{}",
                orig_w, orig_h, w, h, x0, x1, y0, y1
            );
        }
        Some(_) => eprintln!("[alpha] no crop (same size)"),
        None => eprintln!("[alpha] all black after flatten; keeping {}x{}", w, h),
    }

    let mut out = Vec::<u8>::with_capacity(((w * h) as usize + 1) / 2);
    let mut hi: Option<u8> = None;
    for Luma([v]) in trim.pixels() {
        let q = alpha8_to4(*v);
        if let Some(hn) = hi.take() {
            out.push((hn << 4) | q);
        } else {
            hi = Some(q);
        }
    }
    if let Some(hn) = hi.take() {
        out.push(hn << 4);
    }

    (out, w, h)
}

/* ---------- PALETTE pipeline (kept simple, no trim) ---------- */

fn encode_palette(rgba: RgbaImage, w: u32, h: u32) -> (Vec<u8>, u32, u32) {
    let mut out = Vec::<u8>::with_capacity(32 + (w as usize * h as usize));
    let (pal, uniq) = build_palette565(rgba.as_raw());
    for &c in &pal {
        out.push((c & 0xFF) as u8);
        out.push((c >> 8) as u8);
    }
    if uniq > 16 {
        eprintln!("[palette] {} unique RGB565 colors; reduced to 16", uniq);
    }

    let mut changed = 0u64;
    for px in rgba.as_raw().chunks_exact(4) {
        let (idx, d) = nearest_idx(px[0], px[1], px[2], &pal);
        let a4 = alpha8_to4(px[3]);
        out.push((idx << 4) | a4);
        if d != 0 {
            changed += 1;
        }
    }
    eprintln!(
        "[palette] mapped pixels, {:.2}% adjusted",
        (changed as f64) * 100.0 / ((w as u64 * h as u64) as f64)
    );

    (out, w, h)
}

/* ---------- main ---------- */

fn main() -> Result<()> {
    let cli = Cli::parse();
    let input = cli
        .input
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--input is required"))?;
    let img = image::open(input)?;
    let (w0, h0) = img.dimensions();
    let rgba = img.to_rgba8();

    let kind = cli.kind.unwrap_or(Kind::Palette);
    let (body, w, h) = match kind {
        Kind::Alpha => encode_alpha(rgba.clone(), w0, h0),
        Kind::Palette => encode_palette(rgba, w0, h0),
    };

    let mut filebuf = Vec::with_capacity(3 + 32 + body.len());
    write_header(&mut filebuf, w, h, kind)?;
    filebuf.extend_from_slice(&body);

    // ensure .a4 suffix unless already present
    let out_path = ensure_a4_suffix(&cli.output);
    let mut f = File::create(&out_path)?;
    f.write_all(&filebuf)?;

    let tag = match kind {
        Kind::Alpha => "Alpha",
        Kind::Palette => "Palette",
    };
    let palette_bytes = if matches!(kind, Kind::Palette) { 32 } else { 0 };
    eprintln!(
        "[done] wrote {} ({} bytes): {}x{} {}, header=3, body={}{}",
        out_path.display(),
        filebuf.len(),
        w,
        h,
        tag,
        filebuf.len() - 3 - palette_bytes,
        if palette_bytes > 0 {
            ", palette=32"
        } else {
            ""
        }
    );

    Ok(())
}
