#include "aerocore/data.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef AC_PLATFORM_WINDOWS
#include <windows.h>
#include <winhttp.h>
#pragma comment(lib, "winhttp.lib")

static ac_status_t winhttp_download_impl(const char *url, const char *dst_path, int verbose) {
    int wlen = MultiByteToWideChar(CP_UTF8, 0, url, -1, NULL, 0);
    if (wlen <= 0) return AC_ERR_INVALID;
    wchar_t *wurl = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
    if (!wurl) return AC_ERR_ALLOC;
    MultiByteToWideChar(CP_UTF8, 0, url, -1, wurl, wlen);

    URL_COMPONENTS uc;
    memset(&uc, 0, sizeof(uc));
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256] = {0};
    wchar_t path[2048] = {0};
    uc.lpszHostName = host;
    uc.dwHostNameLength = (DWORD)(sizeof(host) / sizeof(host[0]));
    uc.lpszUrlPath = path;
    uc.dwUrlPathLength = (DWORD)(sizeof(path) / sizeof(path[0]));

    if (!WinHttpCrackUrl(wurl, 0, 0, &uc)) {
        free(wurl);
        return AC_ERR_INVALID;
    }
    free(wurl);

    HINTERNET hSession = WinHttpOpen(
        L"AeroCore-C/1.0",
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        WINHTTP_NO_PROXY_NAME,
        WINHTTP_NO_PROXY_BYPASS,
        0
    );
    if (!hSession) return AC_ERR_NET;

    DWORD redir = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(hSession, WINHTTP_OPTION_REDIRECT_POLICY, &redir, sizeof(redir));
    WinHttpSetTimeouts(hSession, 15000, 30000, 30000, 120000);

    HINTERNET hConnect = WinHttpConnect(hSession, host, uc.nPort, 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        return AC_ERR_NET;
    }

    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET hRequest = WinHttpOpenRequest(
        hConnect, L"GET", path, NULL,
        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags
    );
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return AC_ERR_NET;
    }

    ac_status_t st = AC_OK;
    if (!WinHttpSendRequest(hRequest, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(hRequest, NULL)) {
        st = AC_ERR_NET;
    }

    DWORD status_code = 0;
    DWORD sc_sz = sizeof(status_code);
    if (st == AC_OK) {
        WinHttpQueryHeaders(
            hRequest,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            WINHTTP_HEADER_NAME_BY_INDEX,
            &status_code, &sc_sz, WINHTTP_NO_HEADER_INDEX
        );
        if (status_code < 200 || status_code >= 300) {
            if (verbose) fprintf(stderr, "[HTTP] Status %lu for %s\n", (unsigned long)status_code, url);
            st = AC_ERR_NET;
        }
    }

    if (st == AC_OK) {
        FILE *fp = fopen(dst_path, "wb");
        if (!fp) {
            st = AC_ERR_IO;
        } else {
            const size_t BUF_SZ = 256 * 1024;
            uint8_t *buf = (uint8_t *)malloc(BUF_SZ);
            if (!buf) {
                fclose(fp);
                st = AC_ERR_ALLOC;
            } else {
                uint64_t total = 0;
                uint64_t next_log = 50ULL * 1024ULL * 1024ULL;
                for (;;) {
                    DWORD avail = 0;
                    if (!WinHttpQueryDataAvailable(hRequest, &avail)) {
                        st = AC_ERR_NET;
                        break;
                    }
                    if (avail == 0) break;
                    while (avail > 0) {
                        DWORD chunk = (avail > BUF_SZ) ? (DWORD)BUF_SZ : avail;
                        DWORD got = 0;
                        if (!WinHttpReadData(hRequest, buf, chunk, &got)) {
                            st = AC_ERR_NET;
                            break;
                        }
                        if (got == 0) break;
                        if (fwrite(buf, 1, got, fp) != got) {
                            st = AC_ERR_IO;
                            break;
                        }
                        total += got;
                        avail -= got;
                    }
                    if (st != AC_OK) break;
                    if (verbose && total >= next_log) {
                        printf("  [HTTP] Downloaded %.1f MB -> %s\n", (double)total / (1024.0 * 1024.0), dst_path);
                        fflush(stdout);
                        next_log += 50ULL * 1024ULL * 1024ULL;
                    }
                }
                free(buf);
                fclose(fp);
                if (st == AC_OK && verbose) {
                    printf("[HTTP] Saved %.2f MB -> %s\n", (double)total / (1024.0 * 1024.0), dst_path);
                }
            }
        }
    }

    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return st;
}
#endif

ac_status_t ac_http_download_file(const char *url, const char *dst_path, int verbose) {
    if (!url || !dst_path) return AC_ERR_INVALID;
#ifdef AC_PLATFORM_WINDOWS
    return winhttp_download_impl(url, dst_path, verbose);
#else
    /* Portable POSIX fallback invoking system curl */
    char cmd[2048];
    snprintf(cmd, sizeof(cmd), "curl -fsSL -o \"%s\" \"%s\"", dst_path, url);
    return (system(cmd) == 0) ? AC_OK : AC_ERR_NET;
#endif
}

ac_status_t ac_drivaer_fetch_metadata(const char *meta_dir, int verbose) {
    ac_status_t st = ac_mkdir_p(meta_dir);
    if (st != AC_OK) return st;

    const char *base = "https://huggingface.co/datasets/neashton/drivaerml/resolve/main";
    const char *files[4][2] = {
        { "force_mom_all.csv",          "force_mom_all.csv" },
        { "force_mom_constref_all.csv", "force_mom_constref_all.csv" },
        { "geo_parameters_all.csv",     "geo_parameters_all.csv" },
        { "splits/manifest.json",       "manifest.json" }
    };

    for (int i = 0; i < 4; ++i) {
        char url[AC_PATH_MAX * 2];
        char dst[AC_PATH_MAX];
        snprintf(url, sizeof(url), "%s/%s", base, files[i][0]);
        snprintf(dst, sizeof(dst), "%s\\%s", meta_dir, files[i][1]);
        if (ac_file_exists(dst) && ac_file_size(dst) > 100) {
            if (verbose) printf("[Meta] Cached: %s\n", dst);
            continue;
        }
        st = ac_http_download_file(url, dst, verbose);
        if (st != AC_OK) return st;
    }
    return AC_OK;
}

ac_status_t ac_drivaer_stream_run_to_f1surf(
    const ac_config_t *cfg,
    const ac_dataset_meta_t *meta,
    int32_t run_id,
    int verbose
) {
    if (!cfg || !meta || run_id < 1 || run_id > AC_MAX_RUNS) return AC_ERR_INVALID;

    ac_status_t st = ac_mkdir_p(cfg->surf_dir);
    if (st != AC_OK) return st;
    st = ac_mkdir_p(cfg->tmp_dir);
    if (st != AC_OK) return st;

    char surf_path[AC_PATH_MAX];
    snprintf(surf_path, sizeof(surf_path), "%s\\run_%d.f1surf", cfg->surf_dir, run_id);
    if (ac_file_exists(surf_path) && ac_file_size(surf_path) > 1024) {
        /* Verify cached file matches requested n_points */
        ac_surface_t chk;
        if (ac_surface_load(&chk, surf_path) == AC_OK) {
            int ok_pts = (chk.n_points == cfg->n_points && chk.source == AC_SURF_SOURCE_DRIVAERML_VTP);
            ac_surface_free(&chk);
            if (ok_pts) {
                if (verbose) printf("[Stream] Cached .f1surf for run_%d (%d pts): %s\n", run_id, cfg->n_points, surf_path);
                return AC_OK;
            }
        }
    }

    const char *base = "https://huggingface.co/datasets/neashton/drivaerml/resolve/main";
    char url_ref[AC_PATH_MAX * 2], url_area[AC_PATH_MAX * 2], url_vtp[AC_PATH_MAX * 2];
    char tmp_ref[AC_PATH_MAX], tmp_area[AC_PATH_MAX], tmp_vtp[AC_PATH_MAX];

    snprintf(url_ref,  sizeof(url_ref),  "%s/run_%d/geo_ref_%d.csv", base, run_id, run_id);
    snprintf(url_area, sizeof(url_area), "%s/run_%d/boundary_cell_area_%d.npy", base, run_id, run_id);
    snprintf(url_vtp,  sizeof(url_vtp),  "%s/run_%d/boundary_%d.vtp", base, run_id, run_id);

    snprintf(tmp_ref,  sizeof(tmp_ref),  "%s\\geo_ref_%d.csv", cfg->tmp_dir, run_id);
    snprintf(tmp_area, sizeof(tmp_area), "%s\\boundary_cell_area_%d.npy", cfg->tmp_dir, run_id);
    snprintf(tmp_vtp,  sizeof(tmp_vtp),  "%s\\boundary_%d.vtp", cfg->tmp_dir, run_id);

    if (verbose) printf("[Stream] Fetching run_%d strictly onto %s (zero C: usage)...\n", run_id, cfg->tmp_dir);
    st = ac_http_download_file(url_ref, tmp_ref, 0);
    if (st != AC_OK) return st;

    ac_run_meta_t local_meta = meta->runs[run_id];
    ac_meta_load_geo_ref_csv(tmp_ref, &local_meta.l_ref, &local_meta.a_ref, local_meta.cor);

    st = ac_http_download_file(url_area, tmp_area, 0);
    if (st != AC_OK) {
        ac_remove_file(tmp_ref);
        return st;
    }

    st = ac_http_download_file(url_vtp, tmp_vtp, verbose > 1 ? 1 : 0);
    if (st != AC_OK) {
        ac_remove_file(tmp_ref);
        ac_remove_file(tmp_area);
        return st;
    }

    ac_surface_t surf;
    memset(&surf, 0, sizeof(surf));
    double t0 = ac_time_sec();
    st = ac_vtp_stream_parse_to_surface(
        tmp_vtp, tmp_area, &local_meta,
        cfg->n_points, cfg->seed ^ (uint64_t)run_id * 0x9e3779b9ULL, &surf
    );
    double parse_sec = ac_time_sec() - t0;

    if (st == AC_OK) {
        for (int d = 0; d < AC_GEO_PARAM_DIM; ++d) {
            surf.geo_params[d] = (local_meta.geo_params[d] - meta->geo_mean[d]) / meta->geo_std[d];
        }
        ac_aero_forces_t patch_f;
        ac_surface_integrate_forces(&surf, NULL, NULL, NULL, NULL, &patch_f);
        st = ac_surface_save(&surf, surf_path);
        if (verbose && st == AC_OK) {
            printf("[Stream] run_%3d (%4d macro-patches, %.1f KB, %.2fs) | Cd: gt=%.4f raw=%.4f patch=%.4f | Cl: gt=%.4f patch=%.4f\n",
                   run_id, surf.n_points, (double)ac_file_size(surf_path) / 1024.0, parse_sec,
                   surf.cd_gt, surf.cd_integrated_raw, patch_f.cd, surf.cl_gt, patch_f.cl);
            fflush(stdout);
        }
    }
    ac_surface_free(&surf);

    if (cfg->delete_raw_vtp) {
        ac_remove_file(tmp_vtp);
        ac_remove_file(tmp_area);
        ac_remove_file(tmp_ref);
    }
    return st;
}

#ifdef AC_PLATFORM_WINDOWS
typedef struct {
    const ac_config_t       *cfg;
    const ac_dataset_meta_t *meta;
    const int32_t           *run_ids;
    int                      n_runs;
    volatile LONG            next_idx;
    volatile LONG            ok_count;
} stream_pool_t;

static DWORD WINAPI stream_worker_fn(LPVOID arg) {
    stream_pool_t *p = (stream_pool_t *)arg;
    for (;;) {
        LONG idx = InterlockedIncrement(&p->next_idx) - 1;
        if (idx >= p->n_runs) break;
        int32_t rid = p->run_ids[idx];
        if (ac_drivaer_stream_run_to_f1surf(p->cfg, p->meta, rid, 1) == AC_OK) {
            InterlockedIncrement(&p->ok_count);
        } else {
            fprintf(stderr, "[Stream WARN] Failed run_%d (retrying once...)\n", rid);
            if (ac_drivaer_stream_run_to_f1surf(p->cfg, p->meta, rid, 1) == AC_OK) {
                InterlockedIncrement(&p->ok_count);
            }
        }
    }
    return 0;
}
#endif

int ac_drivaer_stream_batch_parallel(
    const ac_config_t *cfg,
    const ac_dataset_meta_t *meta,
    const int32_t *run_ids,
    int n_runs,
    int n_workers
) {
    if (!cfg || !meta || !run_ids || n_runs <= 0) return 0;
    ac_mkdir_p(cfg->surf_dir);
    ac_mkdir_p(cfg->tmp_dir);
    if (n_workers < 1) n_workers = 1;
    if (n_workers > 4) n_workers = 4;

#ifdef AC_PLATFORM_WINDOWS
    if (n_workers > 1 && n_runs > 1) {
        stream_pool_t pool;
        pool.cfg      = cfg;
        pool.meta     = meta;
        pool.run_ids  = run_ids;
        pool.n_runs   = n_runs;
        pool.next_idx = 0;
        pool.ok_count = 0;

        HANDLE threads[4] = {0};
        int nt = (n_workers < n_runs) ? n_workers : n_runs;
        for (int i = 0; i < nt; ++i) {
            threads[i] = CreateThread(NULL, 0, stream_worker_fn, &pool, 0, NULL);
        }
        WaitForMultipleObjects((DWORD)nt, threads, TRUE, INFINITE);
        for (int i = 0; i < nt; ++i) {
            if (threads[i]) CloseHandle(threads[i]);
        }
        return (int)pool.ok_count;
    }
#endif
    int ok = 0;
    for (int i = 0; i < n_runs; ++i) {
        if (ac_drivaer_stream_run_to_f1surf(cfg, meta, run_ids[i], 1) == AC_OK) ok++;
    }
    return ok;
}
