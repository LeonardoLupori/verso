classdef tAtlasLoading < matlab.unittest.TestCase
    %TATLASLOADING Finding and loading BrainGlobe v3 atlases, offline.
    %   Uses matlab/tests/fixtures/brainglobe/ -- a tiny fake atlas laid out
    %   exactly like a brainglobe_atlasapi v3 cache, which the Python test
    %   tests/engine/test_matlab_atlas_fixture.py checks the real library
    %   loads -- and asserts the MATLAB loader returns the same volumes and
    %   colours (expected.json), picking the newest cached version and the
    %   pyramid level matching the atlas resolution, without downloading.
    %
    %   Regenerate the fixture with
    %   `UPDATE_PARITY_FIXTURES=1 uv run pytest tests/engine/test_matlab_atlas_fixture.py`.
    %
    %   Run with: runtests('matlab/tests')

    properties
        BrainglobeDir
        Expected
    end

    methods (TestClassSetup)
        function loadExpected(testCase)
            here = fileparts(mfilename("fullpath"));
            testCase.BrainglobeDir = fullfile(here, "fixtures", "brainglobe");
            testCase.Expected = jsondecode(fileread(fullfile(testCase.BrainglobeDir, "expected.json")));
        end
    end

    methods (Test)
        function loadsTheSameAtlasAsPython(testCase)
            e = testCase.Expected;
            before = tAtlasLoading.listFiles(testCase.BrainglobeDir);
            vol = verso.VersoRegistration.loadAtlasForTesting(e.atlas, testCase.BrainglobeDir);

            shape = e.shape(:)';
            testCase.verifyEqual(vol.Shape, shape);
            testCase.verifyEqual(vol.ResolutionUm, e.resolution_um);
            testCase.verifyEqual(vol.Annotation, int32(tAtlasLoading.fromFlat(e.annotation, shape)));
            reference = tAtlasLoading.fromFlat(e.template, shape);
            testCase.verifyEqual(vol.Reference, reference);
            testCase.verifyEqual(vol.RefScale, 255 / max(reference(:)));

            ids = fieldnames(e.colors);
            testCase.verifyEqual(double(vol.ColorTable.Count), numel(ids) + 1);   % + background 0
            testCase.verifyEqual(vol.ColorTable(0), uint8([0 0 0]));
            for k = 1:numel(ids)
                id = str2double(erase(ids{k}, "x"));
                testCase.verifyEqual(vol.ColorTable(id), uint8(e.colors.(ids{k})(:)'), ids{k});
            end

            % Nothing downloaded or written: the cached level was used.
            testCase.verifyEqual(tAtlasLoading.listFiles(testCase.BrainglobeDir), before);
        end

        function cacheOfAnotherRemoteRaises(testCase)
            tmp = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            copyfile(testCase.BrainglobeDir, tmp.Folder);
            fid = fopen(fullfile(tmp.Folder, "brainglobe-atlasapi", "remote.txt"), "w");
            fprintf(fid, "s3://some-other-bucket/brainglobe-atlasapi\n");
            fclose(fid);
            testCase.verifyError( ...
                @() verso.VersoRegistration.loadAtlasForTesting(testCase.Expected.atlas, tmp.Folder), ...
                "verso:brainglobe:remoteMismatch");
        end

        function removedAtlasDirOptionRaises(testCase)
            testCase.verifyError( ...
                @() verso.VersoRegistration("project-verso.json", "AtlasDir", "D:/old_v2_atlas"), ...
                "verso:VersoRegistration:atlasDirRemoved");
        end
    end

    methods (Static)
        function arr = fromFlat(values, shape)
            % expected.json stores volumes flat in C order.
            arr = permute(reshape(double(values(:)), fliplr(shape)), numel(shape):-1:1);
        end

        function files = listFiles(root)
            d = dir(fullfile(root, "**", "*"));
            d = d(~ismember({d.name}, {'.', '..'}));
            files = sort(string(fullfile({d.folder}, {d.name})));
        end
    end
end
