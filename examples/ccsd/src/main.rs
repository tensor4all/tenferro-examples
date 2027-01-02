use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut tile_size = 3;
    let mut directory = None;
    let mut args = std::env::args_os().skip(1);
    // CONTRACTION-LOOP-OK: parse command-line options.
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--tile-size") => {
                let value = args.next().ok_or("missing --tile-size value")?;
                tile_size = value.to_str().ok_or("invalid tile size")?.parse()?;
                if tile_size == 0 {
                    return Err("tile size must be positive".into());
                }
            }
            Some("--fixture-dir") => {
                directory = Some(PathBuf::from(
                    args.next().ok_or("missing --fixture-dir path")?,
                ))
            }
            _ => return Err("usage: ccsd [--tile-size N] [--fixture-dir PATH]".into()),
        }
    }
    ccsd::verify(directory.as_deref(), tile_size)
}
