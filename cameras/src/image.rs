//! Pictures in: PNG bytes to an 8-bit grey picture, outlines to masks.

pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub on: Vec<bool>,
}

impl Mask {
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> bool {
        self.on[y * self.w + x]
    }
    /// The box (x0, y0, x1, y1), x1/y1 exclusive, of the set pixels; None when empty.
    pub fn bbox(&self) -> Option<(usize, usize, usize, usize)> {
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        for y in 0..self.h {
            for x in 0..self.w {
                if self.on[y * self.w + x] {
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x + 1);
                    y1 = y1.max(y + 1);
                }
            }
        }
        if x0 == usize::MAX {
            None
        } else {
            Some((x0, y0, x1, y1))
        }
    }
    /// Widened by `n` steps of the 4-neighbour cross (scipy's binary_dilation with its default structure, n iterations:
    /// c5 widens each outline by 4 before COLMAP reads it as the feature mask).
    pub fn dilate(&self, n: usize) -> Mask {
        let (w, h) = (self.w, self.h);
        let mut cur = self.on.clone();
        for _ in 0..n {
            let mut next = cur.clone();
            for y in 0..h {
                for x in 0..w {
                    if cur[y * w + x] {
                        continue;
                    }
                    let on = (x > 0 && cur[y * w + x - 1])
                        || (x + 1 < w && cur[y * w + x + 1])
                        || (y > 0 && cur[(y - 1) * w + x])
                        || (y + 1 < h && cur[(y + 1) * w + x]);
                    if on {
                        next[y * w + x] = true;
                    }
                }
            }
            cur = next;
        }
        Mask { w, h, on: cur }
    }
}

fn decode(bytes: &[u8]) -> Result<(usize, usize, usize, Vec<u8>), String> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().map_err(|e| format!("png: {e}"))?;
    let size = reader.output_buffer_size().ok_or("png: size")?;
    let mut buf = vec![0u8; size];
    let info = reader.next_frame(&mut buf).map_err(|e| format!("png: {e}"))?;
    let ch = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => return Err("png: indexed after expand".into()),
    };
    buf.truncate(info.buffer_size());
    Ok((info.width as usize, info.height as usize, ch, buf))
}

/// A PNG picture as 8-bit grey (Rec. 709 luma, rounded), as COLMAP's reader makes it.
pub fn gray_from_png(bytes: &[u8]) -> Result<Gray, String> {
    let (w, h, ch, buf) = decode(bytes)?;
    let mut px = vec![0u8; w * h];
    for i in 0..w * h {
        px[i] = match ch {
            1 | 2 => buf[i * ch],
            _ => {
                let (r, g, b) = (buf[i * ch] as f32, buf[i * ch + 1] as f32, buf[i * ch + 2] as f32);
                (0.2126f32 * r + 0.7152f32 * g + 0.0722f32 * b + 0.5f32).min(255.0) as u8
            }
        };
    }
    Ok(Gray { w, h, px })
}

/// An outline PNG (grey or with alpha: its first channel) as a mask: on where the value is over 127.
pub fn mask_from_png(bytes: &[u8]) -> Result<Mask, String> {
    let (w, h, ch, buf) = decode(bytes)?;
    let on = (0..w * h).map(|i| buf[i * ch] > 127).collect();
    Ok(Mask { w, h, on })
}
