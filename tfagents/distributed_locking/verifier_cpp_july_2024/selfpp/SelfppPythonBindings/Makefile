all: linux

.PHONY: linux
linux:
	( \
		python3 build_linux.py \
	)

.PHONY: clean
clean:
	$(RM) -r */*.egg-info */__pycache__ build  dist wheelhouse __pycache__ *.egg-info *.spec
	find . -name "*.py[co]" -delete