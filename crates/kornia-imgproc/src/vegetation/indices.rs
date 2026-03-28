use kornia_image::{allocator::ImageAllocator, Image, ImageError};

/// Computes the Excess Green Index (ExG) for each pixel in an RGB image.
///
/// The ExG index is defined as: `ExG = 2*G - R - B`, clamped to [0.0, 1.0].
/// It is widely used in precision agriculture to isolate vegetation from
/// soil and other background elements.
///
/// # Arguments
///
/// * `src` - Input RGB image with f32 pixel values normalized to [0.0, 1.0].
/// * `dst` - Output single-channel image where each pixel contains the ExG value.
///
/// # Errors
///
/// Returns [`ImageError`] if the source and destination images have different sizes.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::vegetation::excess_green;
/// use kornia_image::allocator::CpuAllocator;
///
/// let src = Image::<f32, 3, CpuAllocator>::new(
///     ImageSize { width: 1, height: 1 },
///     vec![0.2, 0.6, 0.1],
///     CpuAllocator,
/// ).unwrap();
///
/// let mut dst = Image::<f32, 1, CpuAllocator>::new(
///     ImageSize { width: 1, height: 1 },
///     vec![0.0],
///     CpuAllocator,
/// ).unwrap();
///
/// excess_green(&src, &mut dst).unwrap();
/// ```
pub fn excess_green<A: ImageAllocator>(
    src: &Image<f32, 3, A>,
    dst: &mut Image<f32, 1, A>,
) -> Result<(), ImageError> {
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }
    let src_data = src.as_slice();
    let dst_data = dst.as_slice_mut();
    for (i, pixel) in dst_data.iter_mut().enumerate() {
        let r = src_data[i * 3];
        let g = src_data[i * 3 + 1];
        let b = src_data[i * 3 + 2];
        *pixel = (2.0 * g - r - b).clamp(0.0, 1.0);
    }
    Ok(())
}

/// Computes the Excess Green minus Red Index (ExGR) for each pixel in an RGB image.
///
/// The ExGR index is defined as: `ExGR = 3*G - 2.4*R - B`, clamped to [-1.0, 1.0].
/// It improves on ExG by suppressing red soil and residue, making it more robust
/// for vegetation segmentation under varying soil conditions.
///
/// # Arguments
///
/// * `src` - Input RGB image with f32 pixel values normalized to [0.0, 1.0].
/// * `dst` - Output single-channel image where each pixel contains the ExGR value.
///
/// # Errors
///
/// Returns [`ImageError`] if the source and destination images have different sizes.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::vegetation::excess_green_minus_red;
/// use kornia_image::allocator::CpuAllocator;
///
/// let src = Image::<f32, 3, CpuAllocator>::new(
///     ImageSize { width: 1, height: 1 },
///     vec![0.2, 0.6, 0.1],
///     CpuAllocator,
/// ).unwrap();
///
/// let mut dst = Image::<f32, 1, CpuAllocator>::new(
///     ImageSize { width: 1, height: 1 },
///     vec![0.0],
///     CpuAllocator,
/// ).unwrap();
///
/// excess_green_minus_red(&src, &mut dst).unwrap();
/// ```
pub fn excess_green_minus_red<A: ImageAllocator>(
    src: &Image<f32, 3, A>,
    dst: &mut Image<f32, 1, A>,
) -> Result<(), ImageError> {
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }
    let src_data = src.as_slice();
    let dst_data = dst.as_slice_mut();
    for (i, pixel) in dst_data.iter_mut().enumerate() {
        let r = src_data[i * 3];
        let g = src_data[i * 3 + 1];
        let b = src_data[i * 3 + 2];
        *pixel = (3.0 * g - 2.4 * r - b).clamp(-1.0, 1.0);
    }
    Ok(())
}

/// Computes the Visible Atmospherically Resistant Index (VARI) for each pixel in an RGB image.
///
/// The VARI index is defined as: `VARI = (G - R) / (G + R - B)`, clamped to [-1.0, 1.0].
/// It minimizes the influence of atmospheric effects and illumination differences,
/// making it suitable for estimating vegetation fraction from RGB imagery.
///
/// Pixels where the denominator is zero are assigned a value of 0.0.
///
/// # Arguments
///
/// * `src` - Input RGB image with f32 pixel values normalized to [0.0, 1.0].
/// * `dst` - Output single-channel image where each pixel contains the VARI value.
///
/// # Errors
///
/// Returns [`ImageError`] if the source and destination images have different sizes.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::vegetation::visible_atmospherically_resistant_index;
/// use kornia_image::allocator::CpuAllocator;
///
/// let src = Image::<f32, 3, CpuAllocator>::new(
///     ImageSize { width: 1, height: 1 },
///     vec![0.2, 0.6, 0.1],
///     CpuAllocator,
/// ).unwrap();
///
/// let mut dst = Image::<f32, 1, CpuAllocator>::new(
///     ImageSize { width: 1, height: 1 },
///     vec![0.0],
///     CpuAllocator,
/// ).unwrap();
///
/// visible_atmospherically_resistant_index(&src, &mut dst).unwrap();
/// ```
pub fn visible_atmospherically_resistant_index<A: ImageAllocator>(
    src: &Image<f32, 3, A>,
    dst: &mut Image<f32, 1, A>,
) -> Result<(), ImageError> {
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }
    let src_data = src.as_slice();
    let dst_data = dst.as_slice_mut();
    for (i, pixel) in dst_data.iter_mut().enumerate() {
        let r = src_data[i * 3];
        let g = src_data[i * 3 + 1];
        let b = src_data[i * 3 + 2];
        let denom = g + r - b;
        *pixel = if denom.abs() < f32::EPSILON {
            0.0
        } else {
            ((g - r) / denom).clamp(-1.0, 1.0)
        };
    }
    Ok(())
}

/// Computes the Green Leaf Index (GLI) for each pixel in an RGB image.
///
/// The GLI index is defined as: `GLI = (2*G - R - B) / (2*G + R + B)`, clamped to [-1.0, 1.0].
/// It highlights green vegetation while suppressing soil and dry matter,
/// useful for monitoring crop coverage and canopy density.
///
/// Pixels where the denominator is zero are assigned a value of 0.0.
///
/// # Arguments
///
/// * `src` - Input RGB image with f32 pixel values normalized to [0.0, 1.0].
/// * `dst` - Output single-channel image where each pixel contains the GLI value.
///
/// # Errors
///
/// Returns [`ImageError`] if the source and destination images have different sizes.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::vegetation::green_leaf_index;
/// use kornia_image::allocator::CpuAllocator;
///
/// let src = Image::<f32, 3, CpuAllocator>::new(
///     ImageSize { width: 1, height: 1 },
///     vec![0.2, 0.6, 0.1],
///     CpuAllocator,
/// ).unwrap();
///
/// let mut dst = Image::<f32, 1, CpuAllocator>::new(
///     ImageSize { width: 1, height: 1 },
///     vec![0.0],
///     CpuAllocator,
/// ).unwrap();
///
/// green_leaf_index(&src, &mut dst).unwrap();
/// ```
pub fn green_leaf_index<A: ImageAllocator>(
    src: &Image<f32, 3, A>,
    dst: &mut Image<f32, 1, A>,
) -> Result<(), ImageError> {
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }
    let src_data = src.as_slice();
    let dst_data = dst.as_slice_mut();
    for (i, pixel) in dst_data.iter_mut().enumerate() {
        let r = src_data[i * 3];
        let g = src_data[i * 3 + 1];
        let b = src_data[i * 3 + 2];
        let denom = 2.0 * g + r + b;
        *pixel = if denom.abs() < f32::EPSILON {
            0.0
        } else {
            ((2.0 * g - r - b) / denom).clamp(-1.0, 1.0)
        };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_image::{ImageSize, allocator::CpuAllocator};

    #[test]
    fn test_excess_green_basic() {
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.2, 0.6, 0.1],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        excess_green(&src, &mut dst).unwrap();
        let result = dst.as_slice()[0];
        assert!((result - 0.9).abs() < 1e-6, "Expected 0.9, got {}", result);
    }

    #[test]
    fn test_excess_green_clamp_min() {
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.8, 0.1, 0.6],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        excess_green(&src, &mut dst).unwrap();
        assert_eq!(dst.as_slice()[0], 0.0);
    }

    #[test]
    fn test_excess_green_clamp_max() {
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0, 1.0, 0.0],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        excess_green(&src, &mut dst).unwrap();
        assert_eq!(dst.as_slice()[0], 1.0);
    }

    #[test]
    fn test_excess_green_size_mismatch() {
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 2, height: 1 },
            vec![0.2, 0.6, 0.1, 0.2, 0.6, 0.1],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        assert!(excess_green(&src, &mut dst).is_err());
    }

    #[test]
    fn test_excess_green_minus_red_basic() {
        // ExGR = 3*0.6 - 2.4*0.2 - 0.1 = 1.8 - 0.48 - 0.1 = 1.22 → clamped to 1.0
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.2, 0.6, 0.1],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        excess_green_minus_red(&src, &mut dst).unwrap();
        assert_eq!(dst.as_slice()[0], 1.0);
    }

    #[test]
    fn test_excess_green_minus_red_size_mismatch() {
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 2, height: 1 },
            vec![0.2, 0.6, 0.1, 0.2, 0.6, 0.1],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        assert!(excess_green_minus_red(&src, &mut dst).is_err());
    }

    #[test]
    fn test_vari_basic() {
        // VARI = (0.6 - 0.2) / (0.6 + 0.2 - 0.1) = 0.4 / 0.7 ≈ 0.5714
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.2, 0.6, 0.1],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        visible_atmospherically_resistant_index(&src, &mut dst).unwrap();
        let result = dst.as_slice()[0];
        assert!((result - 0.5714).abs() < 1e-3, "Expected ~0.5714, got {}", result);
    }

    #[test]
    fn test_vari_zero_denominator() {
        // G + R - B = 0 → should return 0.0
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.3, 0.0, 0.3],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        visible_atmospherically_resistant_index(&src, &mut dst).unwrap();
        assert_eq!(dst.as_slice()[0], 0.0);
    }

    #[test]
    fn test_vari_size_mismatch() {
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 2, height: 1 },
            vec![0.2, 0.6, 0.1, 0.2, 0.6, 0.1],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        assert!(visible_atmospherically_resistant_index(&src, &mut dst).is_err());
    }

    #[test]
    fn test_gli_basic() {
        // GLI = (2*0.6 - 0.2 - 0.1) / (2*0.6 + 0.2 + 0.1) = 0.9 / 1.5 = 0.6
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.2, 0.6, 0.1],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        green_leaf_index(&src, &mut dst).unwrap();
        let result = dst.as_slice()[0];
        assert!((result - 0.6).abs() < 1e-6, "Expected 0.6, got {}", result);
    }

    #[test]
    fn test_gli_zero_denominator() {
        // all zeros → denominator is 0 → should return 0.0
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0, 0.0, 0.0],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        green_leaf_index(&src, &mut dst).unwrap();
        assert_eq!(dst.as_slice()[0], 0.0);
    }

    #[test]
    fn test_gli_size_mismatch() {
        let src = Image::<f32, 3, CpuAllocator>::new(
            ImageSize { width: 2, height: 1 },
            vec![0.2, 0.6, 0.1, 0.2, 0.6, 0.1],
            CpuAllocator,
        ).unwrap();
        let mut dst = Image::<f32, 1, CpuAllocator>::new(
            ImageSize { width: 1, height: 1 },
            vec![0.0],
            CpuAllocator,
        ).unwrap();
        assert!(green_leaf_index(&src, &mut dst).is_err());
    }
}