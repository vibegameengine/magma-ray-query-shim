export declare const RAY_QUERY_FEATURE_NAME: "ray-query";
export declare const ACCELERATION_STRUCTURE_INPUT: 0x0800;

export type GPUAccelerationStructureFlags = number;

export interface GPUBlasGeometrySizeDescriptor {
  vertexFormat: "float32x3";
  vertexCount: number;
  indexFormat?: "uint16" | "uint32";
  indexCount?: number;
  flags?: number;
}

export interface GPUBlasDescriptor {
  label?: string;
  flags?: GPUAccelerationStructureFlags;
  geometries: GPUBlasGeometrySizeDescriptor[];
}

export interface GPUTlasDescriptor {
  label?: string;
  flags?: GPUAccelerationStructureFlags;
  maxInstances: number;
}

export interface GPUBlas {
  readonly label: string;
  destroy(): void;
}

export interface GPUTlas {
  readonly label: string;
  destroy(): void;
}

export interface GPUBlasTriangleGeometry {
  vertexBuffer: GPUBuffer;
  vertexOffset?: number;
  vertexStride?: number;
  vertexCount: number;
  vertexFormat?: "float32x3";
  indexBuffer?: GPUBuffer;
  indexOffset?: number;
  indexFormat?: "uint16" | "uint32";
  indexCount?: number;
  flags?: number;
}

export interface GPUBlasBuildEntry {
  blas: GPUBlas;
  geometries: GPUBlasTriangleGeometry[];
}

export interface GPUTlasInstance {
  blas: GPUBlas;
  /** Row-major 3x4 affine object-to-world transform (12 floats). */
  transform: ArrayLike<number>;
  customData?: number;
  mask?: number;
  flags?: number;
}

export interface GPUTlasBuildEntry {
  tlas: GPUTlas;
  instances: GPUTlasInstance[];
}

export interface MagmaRayQueryShimOptions {
  /** Force software BVH compute mode even when native "ray-query" is available. */
  forceSoftware?: boolean;
  /** Initial GPU storage buffer size (bytes) for packed software TLAS/BVH data. Default: 4 MiB. */
  tlasBufferBytes?: number;
}

export interface MagmaRayQueryShimResult {
  /** "hardware" when native DXR 1.1 ("ray-query") is used with zero overhead; "software-bvh" on fallback. */
  mode: "hardware" | "software-bvh";
  device: GPUDevice;
}

/**
 * Installs the WebGPU inline ray-query shim on a GPUDevice.
 * - If `device.features.has("ray-query")` is true (Magma / Bedrock / MegaBrowser with `magma_rt.dll`)
 *   and `options.forceSoftware` is not set, returns `{ mode: "hardware", device }` without wrapping any methods.
 * - Otherwise patches `device` with a 2-level SAH BVH software compute fallback exposing the exact same API and WGSL.
 */
export declare function installMagmaRayQueryShim(
  device: GPUDevice,
  options?: MagmaRayQueryShimOptions
): MagmaRayQueryShimResult;

/**
 * Transpiles WGSL containing `enable magma_ray_query;` into standard WebGPU compute WGSL
 * backed by a packed storage buffer BVH. Returns non-ray-query WGSL untouched.
 */
export declare function transpileWgsl(code: string): string;

export default installMagmaRayQueryShim;

declare global {
  interface GPUDevice {
    createBlas(descriptor: GPUBlasDescriptor): GPUBlas;
    createTlas(descriptor: GPUTlasDescriptor): GPUTlas;
  }

  interface GPUCommandEncoder {
    buildAccelerationStructures(
      blasBuilds: GPUBlasBuildEntry[],
      tlasBuilds?: GPUTlasBuildEntry[]
    ): void;
  }

  interface GPUBindGroupLayoutEntry {
    accelerationStructure?: Record<string, never>;
  }

  interface GPUBufferUsage {
    readonly ACCELERATION_STRUCTURE_INPUT: 0x0800;
  }

  interface Window {
    installMagmaRayQueryShim?: typeof installMagmaRayQueryShim;
  }
}
