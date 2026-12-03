import { test, expect } from '@playwright/test';

test('dashboard loads with studio title and status pill', async ({ page }) => {
  await page.goto('/');
  await expect(page).toHaveTitle(/Project Aether/);
  await expect(page.locator('#pipelineStatusBadge')).toBeVisible();
});

test('api status endpoint returns live telemetry schema', async ({ request }) => {
  const res = await request.get('/api/status');
  expect(res.ok()).toBeTruthy();
  const data = await res.json();
  expect(data).toHaveProperty('current_stage');
  expect(data).toHaveProperty('gpu');
});
