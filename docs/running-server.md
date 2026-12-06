# Running on the course server (Podman), step by step

| | |
|---|---|
| Address | `10.156.207.11` (private address: university network or VPN) |
| User | `ads`; the password is given in class |
| Container runtime | Podman, probably rootless |
| Datasets | `~ads/ADS` (= `/home/ads/ADS`), already there: no download step |
| Hardware | 16 cores, 64 GB RAM. Database: 4 cores + 12 GB; client: 1 core + 2 GB |

The account `ads` is shared by every group, which affects three things:

- **Folder:** our project lives in its own folder.
- **Compose project:** it has its own compose project name, so container, network and volume
  names do not clash.
- **Ports:** none are published on the host.

Run the benchmarks when no other group is running theirs (§2: groups run one after another).

Every compose command below goes through `scripts/compose.sh`. It picks `podman compose` (or
`docker compose`) and exports `COMPOSE_FILE` from `.env`. This matters with `podman-compose`,
which only honors that variable from the environment; without it the CPU-pinning file would be
silently skipped.

**Two ways to type the commands.** Each step shows both:

- **Short commands:** `./wvb ...`, for example `./wvb db 1 1000 10`. [wvb](../wvb) is a small
  script in the repo root that calls the compose commands for you (`./wvb help` lists them).
  Run `alias wvb="$PWD/wvb"` once per login in the project folder, then plain `wvb db 1 1000 10`
  works.
- **Full compose commands:** `scripts/compose.sh run --rm client db 1 1000 10`. Both do exactly
  the same.

Tested locally with Podman 6.2 (rootless, Linux VM), both with the `docker-compose` provider
and with `podman-compose` 1.6.

---

## 0. Before class: push the code

The server gets the code with `git clone`, so everything must be pushed to the university
GitLab (`gitlab` remote):

```bash
git push gitlab main
```

## 1. Log in

```bash
ssh -A ads@10.156.207.11      # -A forwards your SSH key, so git on the server can use it
```

## 2. Check the server (once)

```bash
uname -m                          # x86_64 or aarch64: images are built for this architecture
podman --version
podman compose version            # or: podman-compose version
nproc; free -g; df -h ~
ls ~/ADS                          # one folder per dataset
ls ~/ADS/cohere-small-100k        # train.csv  test.csv  ground_truth.csv  manifest.json
```

The dataset folders must be named as in [config/datasets.toml](../config/datasets.toml)
(`cohere-small-100k`, `nytimes-256-angular`, `glove-200-angular`, `pubmed-arxiv`,
`ccnews-nomic-768-normalized`), each holding `train.csv`. If they are named differently,
point `DATA_DIR` to a folder with symlinks under the expected names:

```bash
mkdir -p ~/groups/weaviate-data && ln -s ~/ADS/<server name> ~/groups/weaviate-data/glove-200-angular
```

**No compose command:**

```bash
pip install --user podman-compose && export COMPOSE=podman-compose
```

### CPU pinning in rootless Podman

The baseline pins cores (`--cpuset-cpus`). Rootless Podman can do that only if systemd
delegates the cgroup controller `cpuset` to the user. By default it does not, and the container
then fails with:

```
crun: controller `cpuset` is not available under /sys/fs/cgroup/user.slice/...
```

Check it:

```bash
cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/cgroup.controllers
# "cpuset cpu io memory pids" -> pinning works
# "cpu io memory pids"        -> no pinning: choose A or B
```

**A. Preferred: ask the admin (teacher) to delegate it once.** This needs root:

```bash
sudo mkdir -p /etc/systemd/system/user@.service.d
printf '[Service]\nDelegate=cpu cpuset io memory pids\n' | sudo tee /etc/systemd/system/user@.service.d/delegate.conf
sudo systemctl daemon-reload
# then every session of `ads` must log out (or reboot) for it to apply
```

We tested exactly this in a Podman VM: after the restart the user slice lists `cpuset`, and
the database container runs pinned to `0-3`.

**B. Without root: CPU quota instead of pinning.** In `.env` set:

```
COMPOSE_FILE=docker-compose.yml
```

The containers are then limited to 4 CPUs (database) and 1 CPU (client) by a CPU quota
(`--cpus`), but not bound to fixed cores. `build.csv` still shows `cores=4` (read from the
cgroup quota). Note it with the results.

## 3. Get the project onto the server

### Recommended: clone the repo and build there

```bash
mkdir -p ~/groups && cd ~/groups
git clone git@gitlab.kis.agh.edu.pl:ads-2026/04-bartlomiej-jucha-bartlomiej-kozka.git weaviate
cd weaviate
```

- **SSH clone:** works with `ssh -A` and your GitLab SSH key; nothing is stored on the shared
  account.
- **HTTPS clone:** use
  `git clone https://gitlab.kis.agh.edu.pl/ads-2026/04-bartlomiej-jucha-bartlomiej-kozka.git weaviate`.
  It asks for your GitLab user name and a personal access token (`read_repository`). Do **not**
  put the token in the URL and do not turn on a credential helper, because others can read this
  account.

Later updates: `cd ~/groups/weaviate && git pull`.

The repository holds everything the run needs. Images are built on the server from the
`Dockerfile`, so they match its CPU architecture. The build pulls the Weaviate and Python base
images and the pinned pip packages.

### If the build hits the Docker Hub pull limit

`cr.weaviate.io` and `docker.io` limit anonymous pulls per IP:

```
toomanyrequests: You have reached your unauthenticated pull rate limit
```

On a server shared by every group this is likely. We hit it on a laptop. Fixes, in order:

1. Log in with any free Docker Hub account: `podman login docker.io`. The limit then counts per
   account. Delete the stored login afterwards: `podman logout docker.io`.
2. Wait about an hour and run the build again.
3. Bring ready images from a laptop. They must be built for the server's architecture
   (`uname -m`, step 2). `podman save` / `podman load` and `SKIP_BUILD=1` were tested; the
   cross-build with `--platform linux/amd64` on an ARM laptop was not (it needs the amd64 base
   images, so it hits the same pull limit on the laptop):

   ```bash
   # on the laptop, in the repo
   podman build --platform linux/amd64 --target db     -t localhost/wvbench-db:latest .
   podman build --platform linux/amd64 --target client -t localhost/wvbench-client:latest .
   podman save -o wvbench-images.tar localhost/wvbench-db:latest localhost/wvbench-client:latest
   scp wvbench-images.tar ads@10.156.207.11:~/groups/weaviate/
   # on the server
   podman load -i ~/groups/weaviate/wvbench-images.tar
   ```

   After `podman load`, never run `build`: it would try to pull the base images again. Start
   with `wvb start` (it builds only when the images are missing) or `scripts/compose.sh up -d db`,
   and use `SKIP_BUILD=1 wvb all ...`.

### Without git access on the server

Copy the committed code from the laptop instead of cloning:

```bash
git archive --format=tar.gz -o weaviate.tar.gz HEAD
scp weaviate.tar.gz ads@10.156.207.11:~/groups/
ssh ads@10.156.207.11 'mkdir -p ~/groups/weaviate && tar -xzf ~/groups/weaviate.tar.gz -C ~/groups/weaviate'
```

## 4. Configure

```bash
cd ~/groups/weaviate
cp .env.example .env
nano .env
```

Set at least:

```
COMPOSE_PROJECT_NAME=wvbench-weaviate
DATA_DIR=/home/ads/ADS
COMPOSE_FILE=docker-compose.yml:docker-compose.pin.yml   # or docker-compose.yml without cpuset (2B)
DB_CPUS=0-3
CLIENT_CPUS=4
DB_MEM_LIMIT=12g
CLIENT_MEM_LIMIT=2g
INDEX=flat
INGEST_MODE=client
HOST_DISK_TYPE=SSD
```

If another group runs at the same time, agree on separate core numbers (for example them `5-8`,
`9`).

## 5. Smoke test (about 2 minutes)

Short commands:

```bash
alias wvb="$PWD/wvb"            # once per login, in ~/groups/weaviate
wvb start                       # builds the images the first time (a few minutes), starts the database
wvb logs                        # wait for "Weaviate 1.40.1 ready", then Ctrl-C
wvb populate cohere-small-100k  # load + check -> one row in results/build.csv
wvb db 1 1000 10                # recall@10: must print 1.000000
wvb db 2 0 5                    # 5 nearest neighbours of id 0
wvb status                      # cpuset, cores, memory limit, what is loaded
```

`wvb status` should show `"cpuset": "0-3"` (with option 2B: all cores and `"cpu_quota": 4.0`),
`"cores": 4` and `"ram_gb": 12.0`.

The same with full compose commands:

```bash
scripts/compose.sh build                      # first time: a few minutes
scripts/compose.sh up -d db
scripts/compose.sh logs db | tail -3          # "wvbench server: Weaviate 1.40.1 ready, listening on :9000"
scripts/compose.sh run --rm populate cohere-small-100k
scripts/compose.sh run --rm client db 1 1000 10         # must print 1.000000
scripts/compose.sh run --rm client db 2 0 5
podman inspect $(podman ps -q --filter name=db) --format 'cpuset={{.HostConfig.CpusetCpus}} cpus={{.HostConfig.NanoCpus}} mem={{.HostConfig.Memory}}'
```

The last line should show `cpuset=0-3` (empty with option 2B), `cpus=4000000000` and
`mem=12884901888`.

`podman compose ps` may show the database as `starting` forever. Rootless health checks need
systemd timers. This is harmless: populate and the client wait for the query server themselves.

## 6. All benchmarks, one dataset after another

One command runs everything. Each dataset, in turn:

1. Delete the database (container and volume), start it empty. Memory peak and disk size start
   from zero, and the previous dataset no longer takes memory or disk.
2. Populate: one `build.csv` row.
3. The full benchmark of all goals with the §3 protocol: rows in `search.csv`.

At the end the database is deleted too, so nothing is left running on the shared server
(`KEEP_DB=1` keeps the last dataset loaded for manual queries).

Run it under `nohup`, so a dropped SSH connection does not stop it:

```bash
cd ~/groups/weaviate
nohup ./wvb all cohere-small-100k nytimes-256-angular glove-200-angular \
      pubmed-arxiv ccnews-nomic-768-normalized > run_all.log 2>&1 &
tail -f run_all.log            # Ctrl-C stops only the tail, not the run
```

`./wvb all` is `scripts/run_all.sh`; either name works.

Rough duration with the flat index (every query scans all vectors): on a laptop cohere took
about 4 minutes. The others scale with rows × dimension, so plan about an hour for all five.
Check progress with `grep -E "^==|goal " run_all.log`.

### Step by step instead (one dataset at a time)

The same run by hand, when you want to look at each step:

```bash
wvb reset                          # delete the database and its data
wvb start                          # empty database
wvb populate glove-200-angular     # -> build.csv
wvb db 1 1000 10 -d glove-200-angular        # optional: a quick look
wvb benchmark glove-200-angular    # all goals -> search.csv (long: run under nohup)
# next dataset: wvb reset, wvb start, wvb populate nytimes-256-angular, ...
```

With full compose commands:

```bash
scripts/compose.sh down -v
scripts/compose.sh up -d db
scripts/compose.sh run --rm populate glove-200-angular
scripts/compose.sh run --rm benchmark glove-200-angular
```

### Extra runs (optional, after the baseline)

```bash
POPULATE_ARGS="--ingest server" BENCHMARK_ARGS="--goals 1" wvb all cohere-small-100k glove-200-angular
POPULATE_ARGS="--index hnsw"    BENCHMARK_ARGS="--sweep 16,32,64,128,256" wvb all glove-200-angular
```

- **`--ingest server`:** loading time with Weaviate server-side batching. Compare `ingest_s`
  in `build.csv` (column `ingest_mode`).
- **`--index hnsw`:** our extra experiment, reported with `index_type=hnsw`. It is not part of
  the baseline comparison.

## 7. Collect the results

The results are in `~/groups/weaviate/results/`:

- `build.csv`: one row per populate.
- `search.csv`: one row per goal and setting.
- `runs/*.json`: hardware, versions and parameters of every run.

Copy them to the laptop and commit them:

```bash
# on the laptop, in the repo
scp ads@10.156.207.11:'~/groups/weaviate/results/{build.csv,search.csv}' results/
scp -r ads@10.156.207.11:'~/groups/weaviate/results/runs' results/
git add results && git commit -m "results: course server run" && git push gitlab main
```

If the class collects the CSV files in one shared place (§6), copy `build.csv` and `search.csv`
there as well.

## 8. Clean up

```bash
wvb reset                       # = scripts/compose.sh down -v: containers, network, database volume
podman image prune -f           # optional
```

Never delete or change anything in `~/ADS`: it is shared by every group.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `controller 'cpuset' is not available` | Step 2: option A (admin) or B (`COMPOSE_FILE=docker-compose.yml`). |
| `toomanyrequests: ... pull rate limit` | Step 3: `podman login docker.io`, wait, or load images from a tar. |
| `short-name resolution` prompt | Should not happen: all image names are fully qualified. |
| `podman compose` not found | `pip install --user podman-compose` and `export COMPOSE=podman-compose`. |
| `cpuset=` empty although `COMPOSE_FILE` includes the pin file | A compose command was run without `scripts/compose.sh` / `wvb`. Use one of them, or `export COMPOSE_FILE=...`. |
| `wvb: command not found` | The alias is set per login: `cd ~/groups/weaviate && alias wvb="$PWD/wvb"`, or type `./wvb`. |
| `permission denied` on `/data` (SELinux) | Ask the teacher. Do not relabel `~/ADS` (`:z`), because it is shared. |
| `dataset not found: /data/<name>` | Wrong `DATA_DIR`, or the folder name differs: see step 2. |
| Database container exits with code 137 | Out of memory: check that no other group's containers run (`podman ps -a`). |
| `query server not ready at http://db:9000` | `scripts/compose.sh logs db`; the database container must be running. |
