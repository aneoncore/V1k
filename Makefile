.PHONY: all rust cuda install clean

all: rust cuda

rust:
	cargo build --release

cuda:
	$(MAKE) -C cuda -j$$(nproc) bin/v1k-cuda bin/v1k-vision

install: all
	mkdir -p $(HOME)/.local/bin
	install -m 755 target/release/v1k $(HOME)/.local/bin/v1k
	install -m 755 cuda/bin/v1k-cuda $(HOME)/.local/bin/v1k-cuda
	install -m 755 cuda/bin/v1k-vision $(HOME)/.local/bin/v1k-vision

clean:
	cargo clean
	$(MAKE) -C cuda clean
