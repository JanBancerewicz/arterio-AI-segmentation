import {http, HttpResponse} from 'msw/http';
import {describe, expect, it} from 'vitest';
import {server} from '../mocks/server.ts';
import {analysisFixture} from '../test/analysisFixtures.ts';
import {saveCorrectedMask} from './analyses.ts';

describe('saveCorrectedMask', () => {
    it('sends the mask as a PNG file with PUT', async () => {
        const id = '11111111-1111-1111-1111-111111111111';
        let received: {name: string; type: string} | null = null;
        server.use(http.put(`/api/v1/analyses/${id}/files/corrected`, async ({request}) => {
            const file = (await request.formData()).get('file');
            received = typeof file === 'string' ? null : file;
            return HttpResponse.json(analysisFixture({correctedAt: '2026-11-20T11:00:00Z'}));
        }));
        const analysis = await saveCorrectedMask(id, new Blob([new Uint8Array([1, 2])], {type: 'image/png'}));
        expect(analysis.correctedAt).toBe('2026-11-20T11:00:00Z');
        expect(received).not.toBeNull();
        expect(received!.type).toBe('image/png');
    });
});
