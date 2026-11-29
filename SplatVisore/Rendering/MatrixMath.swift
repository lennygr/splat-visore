import simd

// Convenzioni del progetto (le stesse di MetalSplatter):
// - mondo destrorso, Y verso l'alto, la camera guarda verso -Z
// - profondità Metal in [0, 1]

enum MatrixMath {
    static func translation(_ t: SIMD3<Float>) -> simd_float4x4 {
        simd_float4x4(columns: (SIMD4<Float>(1, 0, 0, 0),
                                SIMD4<Float>(0, 1, 0, 0),
                                SIMD4<Float>(0, 0, 1, 0),
                                SIMD4<Float>(t.x, t.y, t.z, 1)))
    }

    static func rotation(_ q: simd_quatf) -> simd_float4x4 {
        simd_float4x4(q)
    }

    /// Proiezione prospettica asimmetrica (destrorsa, z Metal in [0,1]).
    /// - Parameter tanAngles: tangenti dei semi-angoli (sinistra, destra, basso, alto), tutte positive.
    static func perspective(tanLeft: Float, tanRight: Float, tanBottom: Float, tanTop: Float,
                            near: Float, far: Float) -> simd_float4x4 {
        let l = -tanLeft * near
        let r = tanRight * near
        let b = -tanBottom * near
        let t = tanTop * near
        let x = 2 * near / (r - l)
        let y = 2 * near / (t - b)
        let a = (r + l) / (r - l)
        let c = (t + b) / (t - b)
        let zs = far / (near - far)
        // Colonne (simd è column-major)
        return simd_float4x4(columns: (SIMD4<Float>(x, 0, 0, 0),
                                       SIMD4<Float>(0, y, 0, 0),
                                       SIMD4<Float>(a, c, zs, -1),
                                       SIMD4<Float>(0, 0, zs * near, 0)))
    }
}
