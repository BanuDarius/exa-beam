SRC_DIR = src
BIN_DIR = bin
INPUT_DIR = input
BUILD_DIR = build
OUTPUT_DIR = output
OUTPUT_IMAGE = output-image
OUTPUT_VIDEO = output-video

CXX = g++
NVCC = nvcc
CUDA_PATH = /usr/local/cuda

ARCH = native
OPT_FLAG = -O3 -march=native -flto=auto -fno-fat-lto-objects
WARNINGS = -Wall -Wextra -Wshadow -Wunused-variable
OPT_FLAG_CUDA = -rdc=true -dlto

CXXFLAGS = -std=c++20 $(OPT_FLAG) -fopenmp $(WARNINGS) -Iinclude -I$(CUDA_PATH)/include/cccl -I$(CUDA_PATH)/include -MMD -MP -g
NVCCFLAGS = -std=c++20 -lineinfo -arch=$(ARCH) $(OPT_FLAG_CUDA) -Iinclude -MMD -MP -g -Xcompiler "-O3 -march=native -fopenmp $(WARNINGS)"

LD = $(NVCC)
LDFLAGS = -arch=$(ARCH) $(OPT_FLAG_CUDA) -Xcompiler "$(OPT_FLAG) -fopenmp"
LDLIBS = -lm

TARGET = $(BIN_DIR)/exa_beam

SRCS_CPP = $(wildcard $(SRC_DIR)/*.cpp)
SRCS_CU = $(wildcard $(SRC_DIR)/*.cu)

OBJS_CPP = $(patsubst $(SRC_DIR)/%.cpp, $(BUILD_DIR)/%.o, $(SRCS_CPP))
OBJS_CU = $(patsubst $(SRC_DIR)/%.cu, $(BUILD_DIR)/%.o, $(SRCS_CU))
OBJS = $(OBJS_CPP) $(OBJS_CU)

all: output-dirs $(TARGET)

fast: OPT_FLAG = -Ofast -march=native -flto=auto
fast: OPT_FLAG_CUDA = -use_fast_math -rdc=true -dlto
fast: all

$(TARGET): $(OBJS) | $(BIN_DIR)
	@$(LD) $(LDFLAGS) -o $@ $^ $(LDLIBS)
	$(info Linking $@.)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	@$(CXX) $(CXXFLAGS) -c $< -o $@
	$(info Compiling CPU $@.)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu | $(BUILD_DIR)
	@$(NVCC) $(NVCCFLAGS) -c $< -o $@
	$(info Compiling CUDA $@.)

$(BIN_DIR) $(BUILD_DIR):
	@mkdir -p $@

output-dirs:
	@mkdir -p $(OUTPUT_DIR) $(OUTPUT_VIDEO) $(OUTPUT_IMAGE) $(INPUT_DIR)
	$(info Created output directories.)

clean:
	@rm -rf $(BUILD_DIR) $(BIN_DIR) $(OUTPUT_DIR) $(OUTPUT_VIDEO) $(OUTPUT_IMAGE) $(INPUT_DIR)
	$(info Removed output directories.)

-include $(OBJS:.o=.d)

.PHONY: all clean output-dirs fast
