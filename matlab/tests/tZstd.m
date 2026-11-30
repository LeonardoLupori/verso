classdef tZstd < matlab.unittest.TestCase
    %TZSTD The pure-MATLAB zstd decoder against reference-library frames.
    %   Reads matlab/tests/fixtures/zstd/ -- frames compressed by the reference
    %   zstd library and committed by tests/engine/test_matlab_zstd_fixtures.py
    %   -- regenerates each payload with the same deterministic generators,
    %   and asserts verso's zstdDecompress reproduces it byte for byte.
    %
    %   Regenerate the fixtures with
    %   `UPDATE_PARITY_FIXTURES=1 uv run pytest tests/engine/test_matlab_zstd_fixtures.py`.
    %
    %   Run with: runtests('matlab/tests')

    properties
        Cases
        FixturesDir
    end

    methods (TestClassSetup)
        function loadManifest(testCase)
            here = fileparts(mfilename("fullpath"));
            testCase.FixturesDir = fullfile(here, "fixtures", "zstd");
            raw = fileread(fullfile(testCase.FixturesDir, "cases.json"));
            testCase.Cases = jsondecode(raw);
        end
    end

    methods (Test)
        function referenceFramesDecodeExactly(testCase)
            for k = 1:numel(testCase.Cases)
                c = testCase.Cases(k);
                src = tZstd.readBytes(fullfile(testCase.FixturesDir, c.file));
                expected = zeros(0, 1, "uint8");
                for j = 1:numel(c.parts)
                    expected = [expected; tZstd.generate(c.parts(j).generator, c.parts(j).n)]; %#ok<AGROW>
                end
                actual = verso.VersoRegistration.zstdDecompressForTesting(src);
                testCase.verifyClass(actual, "uint8", c.name);
                testCase.verifyEqual(actual, expected, c.name);
            end
        end

        function emptyInputGivesEmptyOutput(testCase)
            out = verso.VersoRegistration.zstdDecompressForTesting(zeros(0, 1, "uint8"));
            testCase.verifyEqual(out, zeros(0, 1, "uint8"));
        end

        function badMagicRaises(testCase)
            testCase.verifyError( ...
                @() verso.VersoRegistration.zstdDecompressForTesting(uint8(1:16)'), ...
                "verso:zstd:badMagic");
        end

        function truncatedFrameRaises(testCase)
            src = tZstd.readBytes(fullfile(testCase.FixturesDir, "words_5000.zst"));
            testCase.verifyError( ...
                @() verso.VersoRegistration.zstdDecompressForTesting(src(1:end - 20)), ...
                "verso:zstd:truncated");
        end
    end

    methods (Static)
        function data = readBytes(path)
            fid = fopen(path, "r");
            cleaner = onCleanup(@() fclose(fid));
            data = fread(fid, inf, "*uint8");
        end

        function out = generate(kind, n)
            % Mirrors generate() in tests/engine/test_matlab_zstd_fixtures.py.
            switch string(kind)
                case "zeros"
                    out = zeros(n, 1, "uint8");
                case "ramp"
                    out = uint8(mod((0:n - 1)', 256));
                case "noise"
                    out = uint8(mod(tZstd.lcg(n), 256));
                case "words"
                    vocab = ["atlas" "brain" "section" "verso" "zarr" "chunk" "region" "voxel"];
                    tokens = vocab(mod(tZstd.lcg(floor(n / 4) + 1), 8) + 1);
                    s = char(strjoin(tokens, " "));
                    out = uint8(s(1:n))';
                case "skewed"
                    % 97 + floor(log2(x mod 255 + 1)), as Python's bit_length() - 1.
                    out = uint8(97 + floor(log2(mod(tZstd.lcg(n), 255) + 1)));
                case "noisyrepeat"
                    half = tZstd.generate("noise", floor(n / 2));
                    out = [half; half; zeros(n - 2 * numel(half), 1, "uint8")];
                case "debruijn"
                    % De Bruijn B(4, 4) via Duval's Lyndon-word iteration.
                    seq = zeros(0, 1);
                    w = -1;
                    while ~isempty(w)
                        w(end) = w(end) + 1;
                        if mod(4, numel(w)) == 0
                            seq = [seq; w(:)]; %#ok<AGROW>
                        end
                        m = numel(w);
                        while numel(w) < 4
                            w(end + 1) = w(numel(w) - m + 1); %#ok<AGROW>
                        end
                        while ~isempty(w) && w(end) == 3
                            w(end) = [];
                        end
                    end
                    out = uint8(seq(1:n));
                case "runs"
                    base = tZstd.generate("noise", 100);
                    x = tZstd.lcg(floor(n / 100) + 1);
                    pieces = cell(numel(x), 1);
                    total = 0;
                    for i = 1:numel(x)
                        pieces{i} = [base; repmat(uint8('a'), mod(x(i), 50) + 1, 1)];
                        total = total + numel(pieces{i});
                        if total >= n
                            break
                        end
                    end
                    out = vertcat(pieces{:});
                    out = out(1:n);
                case "labels"
                    labels = uint32([0 997 8 567 614454277 1009 0 315]);
                    k = (0:n / 4 - 1)';
                    v = labels(mod(floor(k / 41) + floor(k / 1000), 8) + 1);
                    out = typecast(v(:), "uint8");   % little-endian on all MATLAB platforms
                otherwise
                    error("unknown generator %s", kind);
            end
        end

        function x = lcg(count)
            % x <- (75 x + 74) mod 65537 from x = 12345.
            x = zeros(count, 1);
            v = 12345;
            for i = 1:count
                v = mod(75 * v + 74, 65537);
                x(i) = v;
            end
        end
    end
end
