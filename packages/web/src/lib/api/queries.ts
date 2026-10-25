// Per-request cached reads. The sidebar slot and the page both ask for the same project / experiment; React's
// cache() makes that one API call per request instead of two.
import "server-only";

import { cache } from "react";
import { api, unwrap } from "./server";

export const getProjects = cache(async () => unwrap(await (await api()).GET("/v1/projects")));

export const getProject = cache(async (projectId: string) =>
  unwrap(await (await api()).GET("/v1/projects/{project_id}", { params: { path: { project_id: projectId } } })),
);

export const getProjectExperiments = cache(async (projectId: string) =>
  unwrap(
    await (await api()).GET("/v1/projects/{project_id}/experiments", {
      params: { path: { project_id: projectId }, query: { limit: 200 } },
    }),
  ),
);

const experimentResponse = cache(async (experimentId: string) =>
  (await api()).GET("/v1/experiments/{experiment_id}", { params: { path: { experiment_id: experimentId } } }),
);
const episodeResponse = cache(async (episodeId: string) =>
  (await api()).GET("/v1/episodes/{episode_id}", { params: { path: { episode_id: episodeId } } }),
);

export const getExperiment = async (experimentId: string) => unwrap(await experimentResponse(experimentId));
export const getEpisode = async (episodeId: string) => unwrap(await episodeResponse(episodeId));

/** Lookups for the sidebar slot: null instead of the not-found page (the page itself decides that). */
export const peekExperiment = async (experimentId: string) => (await experimentResponse(experimentId)).data ?? null;
export const peekEpisode = async (episodeId: string) => (await episodeResponse(episodeId)).data ?? null;

export const getVersions = cache(async (projectId: string) => {
  const client = await api();
  const path = { params: { path: { project_id: projectId } } };
  const [agents, suites] = await Promise.all([
    client.GET("/v1/projects/{project_id}/agent-versions", path).then(unwrap),
    client.GET("/v1/projects/{project_id}/suite-versions", path).then(unwrap),
  ]);
  return { agents, suites };
});

const EPISODE_PAGE = 1000; // the API's maximum page size

/** Every episode of an experiment (the outcome grid needs all of them, not one page). */
export const getAllEpisodes = cache(async (experimentId: string) => {
  const client = await api();
  const items = [];
  for (let offset = 0; ; offset += EPISODE_PAGE) {
    const page = unwrap(
      await client.GET("/v1/experiments/{experiment_id}/episodes", {
        params: { path: { experiment_id: experimentId }, query: { limit: EPISODE_PAGE, offset } },
      }),
    );
    items.push(...page.items);
    if (page.items.length === 0 || items.length >= page.total) return items;
  }
});
