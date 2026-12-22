FUSE_PKG := $(shell pkg-config --exists fuse3 && echo fuse3 || echo fuse)
# libfuse >= 3.12 exposes the configurable multi-threaded loop API.
FUSE_API := $(shell pkg-config --atleast-version=3.12 $(FUSE_PKG) && echo 312 || echo 31)
CC ?= cc
CFLAGS ?= -O2 -g
CFLAGS += -Wall -Wextra -Wno-unused-parameter -D_FILE_OFFSET_BITS=64 -D_GNU_SOURCE \
          -DFUSE_USE_VERSION=$(FUSE_API) $(shell pkg-config --cflags $(FUSE_PKG))
LDLIBS += $(shell pkg-config --libs $(FUSE_PKG)) -lpthread

all: fs_bin

fs_bin: fs.c
	$(CC) $(CFLAGS) -o $@ fs.c $(LDLIBS)

clean:
	rm -f fs_bin

.PHONY: all clean
