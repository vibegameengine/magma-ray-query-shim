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
  forceSoftware?: boolean;
  tlasBufferBytes?: number;
}

export interface MagmaRayQueryShimResult {
  mode: "hardware" | "software-bvh";
  device: GPUDevice;
}

export declare function installMagmaRayQueryShim(
  device: GPUDevice,
  options?: MagmaRayQueryShimOptions
): MagmaRayQueryShimResult;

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
