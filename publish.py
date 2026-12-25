#!/usr/bin/env python3
"""把这个页面传到 GitHub，一个仓库、一个 commit，并打开 GitHub Pages。

用法（网络好的时候运行；中途断了重新运行，会从断的那一批接着传）：
    python3 publish.py

它做的事：
 1 在本目录建 git 仓库（已有就沿用），把页面、脚本和 tiles/ 提交成唯一的一个 commit。data/ 等缓存不提交。
 2 在 GitHub 上建公开仓库 himalaya-3d（已有就沿用）。
 3 GitHub 单次推送上限 2 GB，所以把文件分成若干批（每批约 150 MB）先传到临时分支；
   全部传完后把那个唯一的 commit 推到 main（这时文件都已在服务器上，只需传目录结构），再删掉临时分支。
 4 打开 GitHub Pages，等它部署完，报告结果和网址。

只用标准库。测试用的环境变量：
    HIMA_REMOTE=<地址或本地裸仓库路径>   换一个远端（同时跳过建仓库和 Pages）
    HIMA_BATCH_MB=150                    每批大小
    HIMA_REPO=himalaya-3d                仓库名
    HIMA_STOP_AFTER=<n>                  传完第 n 批就停（模拟中途断掉）
"""
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("HIMA_REPO", "himalaya-3d")
BATCH = float(os.environ.get("HIMA_BATCH_MB", "150")) * 1e6
REMOTE = os.environ.get("HIMA_REMOTE", "")
TMP = "refs/heads/_upload/"
MSG = """喜马拉雅三维地形：页面、脚本和全部瓦片

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
"""
IGNORE = """# 原始数据和缓存不进仓库
/data/
/tiles_synth/
__pycache__/
.DS_Store
*.pyc
"""


class Fail(Exception):
    pass


def run(*cmd, check=True, env=None, inp=None, quiet=True):
    """运行一条命令，返回标准输出。quiet=False 时让它直接往终端打印（推送进度）。"""
    e = dict(os.environ, **(env or {}))
    if quiet:
        r = subprocess.run(cmd, cwd=ROOT, env=e, input=inp, capture_output=True, text=True)
    else:
        r = subprocess.run(cmd, cwd=ROOT, env=e, input=inp, text=True)
    if check and r.returncode:
        raise Fail(f"命令失败：{' '.join(cmd[:6])} …\n{(r.stderr or '').strip()[-600:]}")
    return (r.stdout or "").strip() if quiet else r.returncode


def git(*a, **k):
    return run("git", *a, **k)


def say(s):
    print(s, flush=True)


# ───────────── 1 本地仓库和唯一的 commit ─────────────
def local_commit():
    if not os.path.exists(os.path.join(ROOT, "tiles", "index.json")):
        raise Fail("tiles/index.json 不在，瓦片还没生成")
    if not os.path.isdir(os.path.join(ROOT, ".git")):
        git("init", "-b", "main")
        say("已在本目录建 git 仓库")
    for k, v in (("core.compression", "0"), ("pack.window", "0"), ("pack.depth", "0"), ("gc.auto", "0"),
                 ("http.postBuffer", "314572800"), ("http.version", "HTTP/1.1")):
        git("config", k, v)             # 瓦片本身已压缩，不必再压；每批用定长请求体，代理更不容易断
    with open(os.path.join(ROOT, ".gitignore"), "w") as f:
        f.write(IGNORE)
    open(os.path.join(ROOT, ".nojekyll"), "a").close()
    say("整理文件清单（第一次要读一遍约 2 GB 的瓦片，一两分钟）…")
    git("add", "-A")
    has_head = run("git", "rev-parse", "-q", "--verify", "HEAD", check=False) != ""
    if not has_head:
        git("commit", "-q", "-m", MSG)
    elif git("status", "--porcelain"):
        git("commit", "-q", "--amend", "-m", MSG)        # 有改动就并进同一个 commit，始终只有一个
    n = int(git("rev-list", "--count", "HEAD"))
    if n != 1:
        raise Fail(f"本地仓库有 {n} 个 commit，不是 1 个；先处理好再运行")
    return git("rev-parse", "HEAD")


# ───────────── 2 远端 ─────────────
def remote_url():
    if REMOTE:
        return REMOTE, None
    if subprocess.run(["gh", "auth", "status"], capture_output=True).returncode:
        raise Fail("gh 没登录，先运行 gh auth login")
    owner = run("gh", "api", "user", "-q", ".login")
    full = f"{owner}/{REPO}"
    if not run("gh", "repo", "view", full, "--json", "name", "-q", ".name", check=False):
        run("gh", "repo", "create", full, "--public", "--description", "喜马拉雅三维地形：真实地形加真实卫星影像，按需加载")
        say(f"已建公开仓库 {full}")
    return f"https://github.com/{full}.git", full


def remote_refs(url):
    out = git("ls-remote", url)
    return {l.split("\t")[1]: l.split("\t")[0] for l in out.splitlines() if "\t" in l}


def have_locally(sha):
    return subprocess.run(["git", "cat-file", "-e", sha + "^{commit}"], cwd=ROOT, capture_output=True).returncode == 0


def push(url, spec, what, force=False):
    for k in range(1, 6):
        t = time.time()
        code = run("git", "push", "--progress", *(["--force"] if force else []), url, spec, quiet=False, check=False)
        if code == 0:
            return time.time() - t
        say(f"  {what} 第 {k} 次没传上去，{10 * k} 秒后重试")
        time.sleep(10 * k)
    raise Fail(f"{what} 连续 5 次没传上去。网络好了重新运行，会从这一批接着传")


# ───────────── 3 分批 ─────────────
def blobs(commit):
    """commit 里的全部文件：[(路径, 对象号, 字节数, 模式)]。"""
    out = []
    for l in git("ls-tree", "-r", "-l", "-z", commit).split("\0"):
        if l:
            meta, path = l.split("\t", 1)
            mode, _, sha, size = meta.split()
            out.append((path, sha, int(size), mode))
    return out


def unit_of(path):
    p = path.split("/")
    return "/".join(p[:4]) if p[0] == "tiles" and len(p) >= 5 else ""      # tiles/<类>/<级>/<列> 为一个单元，其余归到一起


def batches(files, skip):
    """把还没上传的文件按单元装成若干批，每批不超过 BATCH。"""
    units = {}
    for f in files:
        if f[1] not in skip:
            units.setdefault(unit_of(f[0]), []).append(f)
    out, cur, size = [], [], 0
    for u in sorted(units):
        s = sum(f[2] for f in units[u])
        if cur and size + s > BATCH:
            out.append(cur)
            cur, size = [], 0
        cur += units[u]
        size += s
    if cur:
        out.append(cur)
    return out


def batch_commit(files):
    """只含这一批文件的一个独立 commit（不读文件，直接用已有对象拼目录）。日期固定，所以重跑时编号不变。"""
    with tempfile.TemporaryDirectory() as d:
        env = dict(GIT_INDEX_FILE=os.path.join(d, "index"), GIT_AUTHOR_DATE="2026-01-01T00:00:00Z", GIT_COMMITTER_DATE="2026-01-01T00:00:00Z")
        git("update-index", "-z", "--index-info", env=env, inp="".join(f"{m} {s}\t{p}\0" for p, s, _, m in files))
        tree = git("write-tree", env=env)
        return git("commit-tree", tree, "-m", "upload batch", env=env)


def upload(url, head):
    refs = remote_refs(url)
    if refs.get("refs/heads/main") == head and not any(r.startswith(TMP) for r in refs):
        say("远端已经是最新的，不用再传")
        return
    files = blobs(head)
    total = sum(f[2] for f in files)
    done = set()                                    # 服务器上已经有的文件对象
    for ref, sha in refs.items():
        if (ref == "refs/heads/main" or ref.startswith(TMP)) and have_locally(sha):
            done |= {f[1] for f in blobs(sha)}
    todo = batches(files, done)
    left = sum(f[2] for b in todo for f in b)
    say(f"共 {len(files)} 个文件 {total / 1e6:.0f} MB；服务器上已有 {(total - left) / 1e6:.0f} MB，还要传 {left / 1e6:.0f} MB，分 {len(todo)} 批")
    used = [int(r[len(TMP):]) for r in refs if r.startswith(TMP) and r[len(TMP):].isdigit()]
    k0, sent, t0 = max(used, default=0), 0, time.time()
    for i, b in enumerate(todo, 1):
        size = sum(f[2] for f in b)
        c = batch_commit(b)
        first = "refs/heads/main" not in refs and i == 1
        # 新仓库的第一批直接放到 main，这样默认分支就是 main；最后再换成那个唯一的 commit
        ref = "refs/heads/main" if first else f"{TMP}{k0 + i:03d}"
        say(f"第 {i}/{len(todo)} 批，{size / 1e6:.0f} MB …")
        dt = push(url, f"{c}:{ref}", f"第 {i} 批", force=first)
        sent += size
        if os.environ.get("HIMA_STOP_AFTER") == str(i):          # 测试用：模拟中途断掉
            raise Fail(f"按 HIMA_STOP_AFTER 在第 {i} 批后停下")
        rate = sent / max(time.time() - t0, 1)
        say(f"  完成，这一批 {size / 1e6 / max(dt, 1):.2f} MB/s；累计 {sent / 1e6:.0f}/{left / 1e6:.0f} MB，"
            f"估计还要 {(left - sent) / max(rate, 1) / 60:.0f} 分钟")
    say("推送最终的那一个 commit（文件都已在服务器上，这一步很小）…")
    push(url, f"{head}:refs/heads/main", "最终 commit", force=True)
    tmp = [r for r in remote_refs(url) if r.startswith(TMP)]
    for i in range(0, len(tmp), 50):
        run("git", "push", "-q", url, *[":" + r for r in tmp[i:i + 50]])
    refs = remote_refs(url)
    if refs.get("refs/heads/main") != head or any(r.startswith(TMP) for r in refs):
        raise Fail("推送后远端状态不对，重新运行一次")
    say("仓库已是一个 commit，临时分支已删")


# ───────────── 4 Pages ─────────────
def pages(full, head):
    owner = full.split("/")[0]
    site = f"https://{owner.lower()}.github.io/{REPO}/"
    n = run("gh", "api", f"repos/{full}/commits?per_page=5", "-q", "length")
    say(f"GitHub 上 main 的 commit 数：{n}")
    if not run("gh", "api", f"repos/{full}/pages", "-q", ".html_url", check=False):
        run("gh", "api", "-X", "POST", f"repos/{full}/pages", "-f", "build_type=legacy", "-f", "source[branch]=main", "-f", "source[path]=/")
        say("已打开 GitHub Pages（main 分支根目录）")
    say("等 Pages 部署（最多 20 分钟）。这个站点约 2 GB，超过官方支持的 1 GB，可能失败 …")
    t0, st = time.time(), ""
    while time.time() - t0 < 1200:
        r = run("gh", "api", f"repos/{full}/pages/builds/latest", "-q", '.commit + " " + .status + " " + (.error.message // "")', check=False) or ""
        st = r.split(" ", 1)[1] if r.startswith(head) else ""        # 只认这一个 commit 的部署，不认以前的
        if st.startswith(("built", "errored")):
            break
        time.sleep(20)
    if st.startswith("built"):
        code = run("curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "30", site + "tiles/index.json", check=False)
        return f"DONE 已发布：{site}（刚部署完，tiles/index.json 返回 {code}；新内容最多要等 10 分钟缓存）"
    if st.startswith("errored"):
        return f"FAILED 文件都已传到仓库（一个 commit），但 Pages 部署失败：{st}。多半是站点超过 1 GB，需要改用压缩方案或拆仓库"
    return f"TIMEOUT 文件都已传到仓库（一个 commit），Pages 20 分钟还没部署完（状态：{st or '未知'}）。稍后打开 {site} 看看"


def main():
    t0 = time.time()
    try:
        head = local_commit()
        url, full = remote_url()
        say(f"远端：{url}")
        upload(url, head)
        line = pages(full, head) if full else "DONE 已传到测试远端（没有建仓库，也没有开 Pages）"
    except Fail as e:
        line = f"FAILED {e}"
    except KeyboardInterrupt:
        line = "FAILED 被中断。重新运行会从断的那一批接着传"
    except Exception as e:                                # 任何意外都给一行结论
        line = f"FAILED {type(e).__name__}: {e}"
    say(f"{line}\n用时 {(time.time() - t0) / 60:.1f} 分钟")
    sys.exit(0 if line.startswith("DONE") else 1)


if __name__ == "__main__":
    main()
