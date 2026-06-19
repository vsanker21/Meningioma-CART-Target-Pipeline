"""Quick check that OpenMM CUDA platform is available."""
import openmm as mm

names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
print("platforms:", names)
cuda = mm.Platform.getPlatformByName("CUDA")
print("CUDA speed:", cuda.getSpeed())
