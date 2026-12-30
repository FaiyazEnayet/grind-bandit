package com.grindbandit.experiment;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

/**
 * Team-Draft Interleaving for paired online ranking evaluation, comparing two
 * ranked lists within the same user session.
 */
public final class InterleavingEvaluator {

    public static final class InterleavedList {
        public final int[] items;
        public final int[] teamOwner;

        public InterleavedList(int[] items, int[] teamOwner) {
            this.items = items;
            this.teamOwner = teamOwner;
        }
    }

    public static final class InterleavingSummary {
        public final int winsA;
        public final int winsB;
        public final int ties;
        public final double winRateA;
        public final double zScore;

        public InterleavingSummary(int winsA, int winsB, int ties) {
            this.winsA = winsA;
            this.winsB = winsB;
            this.ties = ties;
            int decisive = winsA + winsB;
            this.winRateA = decisive > 0 ? (double) winsA / decisive : 0.5;
            this.zScore = decisive > 0 ? (winsA - 0.5 * decisive) / Math.sqrt(0.25 * decisive) : 0.0;
        }
    }

    private InterleavingEvaluator() {}

    public static InterleavedList teamDraft(int[] listA, int[] listB, int maxLength, Random rng) {
        List<Integer> outItems = new ArrayList<>();
        List<Integer> outOwners = new ArrayList<>();
        Set<Integer> used = new HashSet<>();
        int idxA = 0;
        int idxB = 0;
        int countA = 0;
        int countB = 0;

        while (outItems.size() < maxLength && (idxA < listA.length || idxB < listB.length)) {
            boolean pickA;
            if (countA < countB) {
                pickA = true;
            } else if (countB < countA) {
                pickA = false;
            } else {
                pickA = rng.nextBoolean();
            }

            if (pickA) {
                while (idxA < listA.length && used.contains(listA[idxA])) idxA++;
                if (idxA < listA.length) {
                    int item = listA[idxA++];
                    used.add(item);
                    outItems.add(item);
                    outOwners.add(0);
                    countA++;
                } else {
                    countA = Integer.MAX_VALUE;
                }
            } else {
                while (idxB < listB.length && used.contains(listB[idxB])) idxB++;
                if (idxB < listB.length) {
                    int item = listB[idxB++];
                    used.add(item);
                    outItems.add(item);
                    outOwners.add(1);
                    countB++;
                } else {
                    countB = Integer.MAX_VALUE;
                }
            }
        }

        int[] items = new int[outItems.size()];
        int[] owners = new int[outOwners.size()];
        for (int i = 0; i < outItems.size(); i++) {
            items[i] = outItems.get(i);
            owners[i] = outOwners.get(i);
        }
        return new InterleavedList(items, owners);
    }

    public static InterleavingSummary scoreClicks(List<InterleavedList> sessions, List<int[]> clickedPositions) {
        int winsA = 0;
        int winsB = 0;
        int ties = 0;
        for (int s = 0; s < sessions.size(); s++) {
            InterleavedList il = sessions.get(s);
            int[] clicks = clickedPositions.get(s);
            int ca = 0;
            int cb = 0;
            for (int pos : clicks) {
                if (pos >= 0 && pos < il.teamOwner.length) {
                    if (il.teamOwner[pos] == 0) ca++;
                    else cb++;
                }
            }
            if (ca > cb) winsA++;
            else if (cb > ca) winsB++;
            else ties++;
        }
        return new InterleavingSummary(winsA, winsB, ties);
    }
}
