import {useMutation, useQueryClient} from '@tanstack/react-query';
import type {Analysis} from '../api/Analysis.ts';
import {deleteCorrectedMask, saveCorrectedMask} from '../api/analyses.ts';
import {analysisKeys} from './analysisKeys.ts';

const useCorrectedMaskMutation = <T>(id: string, mutationFn: (input: T) => Promise<Analysis>) => {
    const client = useQueryClient();
    return useMutation({
        mutationFn,
        onSuccess: analysis => {
            client.removeQueries({queryKey: [...analysisKeys.detail(id), 'file', 'corrected']});
            client.setQueryData(analysisKeys.detail(id), analysis);
            void client.invalidateQueries({queryKey: analysisKeys.list()});
        },
    });
};

export const useSaveCorrectedMask = (id: string) =>
    useCorrectedMaskMutation(id, (mask: Blob) => saveCorrectedMask(id, mask));

export const useDeleteCorrectedMask = (id: string) =>
    useCorrectedMaskMutation(id, () => deleteCorrectedMask(id));
