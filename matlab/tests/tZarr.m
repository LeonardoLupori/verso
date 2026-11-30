classdef tZarr < matlab.unittest.TestCase
    %TZARR The MATLAB Zarr v3 reader against arrays written by zarr-python.
    %   Reads matlab/tests/fixtures/zarr/ -- small Zarr v3 stores written by
    %   the reference zarr library (tests/engine/test_matlab_zarr_fixtures.py)
    %   with their expected contents in cases.json -- and asserts verso's
    %   readZarrArray returns exactly those contents, in Zarr axis order.
    %
    %   Regenerate the fixtures with
    %   `UPDATE_PARITY_FIXTURES=1 uv run pytest tests/engine/test_matlab_zarr_fixtures.py`.
    %
    %   Run with: runtests('matlab/tests')

    properties
        Cases
        FixturesDir
    end

    methods (TestClassSetup)
        function loadManifest(testCase)
            here = fileparts(mfilename("fullpath"));
            testCase.FixturesDir = fullfile(here, "fixtures", "zarr");
            testCase.Cases = jsondecode(fileread(fullfile(testCase.FixturesDir, "cases.json")));
        end
    end

    methods (Test)
        function arraysReadExactly(testCase)
            for k = 1:numel(testCase.Cases)
                c = testCase.Cases(k);
                actual = verso.VersoRegistration.readZarrArrayForTesting( ...
                    fullfile(testCase.FixturesDir, c.name));
                testCase.verifyEqual(actual, tZarr.expected(c), c.name);
            end
        end

        function missingArrayRaises(testCase)
            testCase.verifyError( ...
                @() verso.VersoRegistration.readZarrArrayForTesting( ...
                    fullfile(testCase.FixturesDir, "no_such_array")), ...
                "verso:zarr:notFound");
        end

        function unsupportedCodecRaises(testCase)
            % Copy a fixture and swap its compressor for one the reader
            % does not implement: it must refuse rather than misread.
            tmp = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            dst = fullfile(tmp.Folder, "gzip_array");
            copyfile(fullfile(testCase.FixturesDir, "int16_1d"), dst);
            metaPath = fullfile(dst, "zarr.json");
            meta = fileread(metaPath);
            fid = fopen(metaPath, "w");
            fwrite(fid, strrep(meta, """zstd""", """gzip"""));
            fclose(fid);
            testCase.verifyError( ...
                @() verso.VersoRegistration.readZarrArrayForTesting(dst), ...
                "verso:zarr:unsupported");
        end
    end

    methods (Static)
        function arr = expected(c)
            % cases.json stores values flat in C order; rebuild in Zarr
            % axis order with the matching MATLAB class.
            classes = struct("uint8", "uint8", "uint16", "uint16", "uint32", "uint32", ...
                "int16", "int16", "float32", "single");
            shape = c.shape(:)';
            values = cast(c.values(:), classes.(c.dtype));
            if isscalar(shape)
                arr = values;
            else
                arr = permute(reshape(values, fliplr(shape)), numel(shape):-1:1);
            end
        end
    end
end
