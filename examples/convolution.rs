//! Compare zero-padded cross-correlation to explicit patch dot products.
fn direct(x: &[i32; 9], k: &[i32; 4], pad: i32, step: i32) -> Vec<i32> {
    let n = 1 + (3+2*pad-2)/step;
    let mut y = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let mut value = 0;
            for r in 0..2 {
                for c in 0..2 {
                    let (a,b) = (i*step+r-pad,j*step+c-pad);
                    if (0..3).contains(&a) && (0..3).contains(&b) {
                        value += x[(3*a+b) as usize] * k[(2*r+c) as usize];
                    }
                }
            }
            y.push(value);
        }
    }
    y
}
fn patches(x: &[i32; 9], k: &[i32; 4], pad: usize, step: usize) -> Vec<i32> {
    let n = 3+2*pad;
    let mut a = vec![vec![0;n];n];
    for (r,row) in x.chunks_exact(3).enumerate() {
        a[pad+r][pad..pad+3].copy_from_slice(row);
    }
    let mut y = Vec::new();
    for i in (0..n-1).step_by(step) {
        for j in (0..n-1).step_by(step) {
            let row = [a[i][j],a[i][j+1],a[i+1][j],a[i+1][j+1]];
            y.push(row.into_iter().zip(k).map(|(v,w)| v*w).sum());
        }
    }
    y
}
fn main() {
    let mut cases = 0;
    for bits in 0..512 {
        let x = std::array::from_fn(|j| (bits>>j)&1);
        for w in 0..16 {
            let k = std::array::from_fn(|j| 2*((w>>j)&1)-1);
            for (pad,step) in [(0,1),(1,1),(1,2)] {
                assert_eq!(direct(&x,&k,pad,step),patches(&x,&k,pad as usize,step as usize));
                cases += 1;
            }
        }
    }
    let x = [1,0,0,0,0,0,0,0,0];
    assert_eq!(direct(&x,&[1,2,3,4],0,1),[1,0,0,0]);
    assert_eq!(direct(&x,&[4,3,2,1],0,1),[4,0,0,0]);
    assert_eq!(cases,24576);
    println!("24,576 cross-correlation cases match extracted patches; kernel orientation checked");
}
