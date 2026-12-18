.PHONY: fmt build install doctor check

fmt:
	cargo fmt
	ruff format
	find hanzo-* -type f \( -name "*.metal" -o -name "*.c" -o -name "*.cu" -o -name "*.hpp" -o -name "*.h" -o -name "*.cpp" \) -exec clang-format -i {} +

build:
	./scripts/build.sh

install:
	./scripts/build.sh --install

check:
	./scripts/build.sh --check

doctor:
	@if [ -x target/release/hanzo-engine ]; then \
		./target/release/hanzo-engine doctor; \
	elif [ -x target/debug/hanzo-engine ]; then \
		./target/debug/hanzo-engine doctor; \
	else \
		cargo run -p hanzo-cli --bin hanzo-engine -- doctor; \
	fi
