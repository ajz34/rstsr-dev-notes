# 一些开发 RSTSR 时的临时笔记与经验

这个 repo 将会用于记录一些临时性的、不成系统的笔记。

需要单开一个 repo 的情形一般是要考虑性能的情况。这里的例子大多会处理性能问题。

笔记在 notes 目录。Python 代码在 python_code 目录。Rust 代码在 tests 目录。
编译需要 `-C target-cpu=native -C llvm-args=-fp-contract=fast` 以及 `opt-level=3`；在 debug 模式下运行。
