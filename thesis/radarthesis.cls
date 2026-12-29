\NeedsTeXFormat{LaTeX2e}[2020-10-01]
\ProvidesClass{radarthesis}[2026/08/27 v1.1 Generic Chinese master's thesis class]

% Project-local Chinese master's thesis class.  School-specific measurements,
% cover artwork and mandatory statement wording can be replaced here without
% touching chapter content or bibliography keys.
\LoadClass[UTF8,zihao=-4,oneside,openany]{ctexbook}

\RequirePackage{iftex}
\ifXeTeX\else
  \ClassError{radarthesis}{XeLaTeX is required}{Compile with `latexmk -xelatex main.tex'.}
\fi

\RequirePackage[
  a4paper,
  top=2.6cm,
  bottom=2.6cm,
  left=3.0cm,
  right=2.6cm,
  headheight=15pt,
  headsep=0.8cm,
  footskip=1.1cm
]{geometry}
\RequirePackage{amsmath,amssymb,bm}
\RequirePackage{booktabs,longtable,multirow,array,tabularx}
\RequirePackage{graphicx}
\RequirePackage{siunitx}
\RequirePackage{enumitem}
\RequirePackage{algorithm}
\RequirePackage{algpseudocode}
% Do not load `underscore`: active `_` can collide with hyperref/biblatex in
% `\label`/`\ref` and `.aux` `\newlabel` keys on TeX Live 2023.
\RequirePackage{xcolor}
\RequirePackage{caption}
\RequirePackage{subcaption}
\RequirePackage{setspace}
\RequirePackage{fancyhdr}
\RequirePackage{keyval}
\RequirePackage{hyperref}
\RequirePackage{bookmark}

% ---------- PDF metadata and links ----------
\hypersetup{
  unicode=true,
  colorlinks=true,
  linkcolor=black,
  citecolor=black,
  urlcolor=blue,
  bookmarksnumbered=true,
  bookmarksopen=true,
  pdfdisplaydoctitle=true
}

% ---------- Typography ----------
% Chinese and Latin fonts are delegated to ctex/TeX Live so that the class
% does not depend on a proprietary system font.  Replace this policy only when
% an official university specification is available.
\setstretch{1.35}
\setlength{\parindent}{2em}
\setlength{\parskip}{0pt}
\setlength{\emergencystretch}{2em}
\allowdisplaybreaks[3]

\ctexset{
  chapter = {
    name       = {第,章},
    number     = \arabic{chapter},
    format     = \centering\heiti\zihao{3},
    aftername  = \quad,
    beforeskip = 20pt,
    afterskip  = 24pt
  },
  section = {
    format     = \heiti\zihao{4},
    beforeskip = 12pt,
    afterskip  = 6pt
  },
  subsection = {
    format     = \heiti\zihao{-4},
    beforeskip = 10pt,
    afterskip  = 4pt
  },
  subsubsection = {
    format     = \heiti\zihao{-4},
    beforeskip = 8pt,
    afterskip  = 4pt
  }
}

\captionsetup{font=small,labelfont=bf,labelsep=quad}
\captionsetup[sub]{font=small,labelfont=normalfont}
\sisetup{detect-all,per-mode=symbol}
\floatname{algorithm}{算法}
\algrenewcommand\algorithmicrequire{\textbf{输入：}}
\algrenewcommand\algorithmicensure{\textbf{输出：}}
\setlist{nosep}

% ---------- Page style ----------
\pagestyle{fancy}
\fancyhf{}
\fancyhead[C]{\zihao{-5}\nouppercase{\leftmark}}
\fancyfoot[C]{\zihao{-5}\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\footrulewidth}{0pt}
\fancypagestyle{plain}{%
  \fancyhf{}
  \fancyfoot[C]{\zihao{-5}\thepage}
  \renewcommand{\headrulewidth}{0pt}
  \renewcommand{\footrulewidth}{0pt}
}

% ---------- Metadata ----------
\def\thesis@university{学校名称待填}
\def\thesis@school{学院名称待填}
\def\thesis@title{论文题目待填}
\def\thesis@englishtitle{English title to be supplied}
\def\thesis@author{待填}
\def\thesis@studentid{待填}
\def\thesis@advisor{待填}
\def\thesis@degree{待填}
\def\thesis@major{待填}
\def\thesis@researchfield{待填}
\def\thesis@classification{待填}
\def\thesis@secrecy{公开}
\def\thesis@date{\today}

\define@key{radarthesis}{university}{\gdef\thesis@university{#1}}
\define@key{radarthesis}{school}{\gdef\thesis@school{#1}}
\define@key{radarthesis}{title}{\gdef\thesis@title{#1}}
\define@key{radarthesis}{english-title}{\gdef\thesis@englishtitle{#1}}
\define@key{radarthesis}{author}{\gdef\thesis@author{#1}}
\define@key{radarthesis}{student-id}{\gdef\thesis@studentid{#1}}
\define@key{radarthesis}{advisor}{\gdef\thesis@advisor{#1}}
\define@key{radarthesis}{degree}{\gdef\thesis@degree{#1}}
\define@key{radarthesis}{major}{\gdef\thesis@major{#1}}
\define@key{radarthesis}{research-field}{\gdef\thesis@researchfield{#1}}
\define@key{radarthesis}{classification}{\gdef\thesis@classification{#1}}
\define@key{radarthesis}{secrecy}{\gdef\thesis@secrecy{#1}}
\define@key{radarthesis}{date}{\gdef\thesis@date{#1}}
\newcommand{\thesissetup}[1]{\setkeys{radarthesis}{#1}}

\newcommand{\ThesisTitle}{\thesis@title}
\newcommand{\ThesisEnglishTitle}{\thesis@englishtitle}
\newcommand{\ThesisAuthor}{\thesis@author}
\newcommand{\ThesisUniversity}{\thesis@university}
\newcommand{\ThesisDate}{\thesis@date}

% ---------- Front matter ----------
\newcommand{\makethesistitle}{%
  \hypersetup{
    pdftitle={\thesis@title},
    pdfauthor={\thesis@author},
    pdfsubject={硕士学位论文},
    pdfkeywords={雷达干扰决策, 强化学习, 多功能雷达}
  }%
  \begin{titlepage}
    \thispagestyle{empty}
    \centering
    \begin{minipage}{0.92\textwidth}
      \zihao{5}
      分类号：\thesis@classification\hfill 密级：\thesis@secrecy
    \end{minipage}

    \vspace{2.2cm}
    {\heiti\zihao{2}\thesis@university\par}
    \vspace{0.8cm}
    {\heiti\zihao{-2}硕士学位论文\par}

    \vspace{2.2cm}
    {\heiti\zihao{2}\thesis@title\par}
    \vspace{0.8cm}
    {\rmfamily\bfseries\zihao{4}\thesis@englishtitle\par}

    \vfill
    \renewcommand{\arraystretch}{1.55}
    \begin{tabularx}{0.78\textwidth}{>{\heiti}l X}
      作者姓名： & \thesis@author \\
      学\hspace{2em}号： & \thesis@studentid \\
      指导教师： & \thesis@advisor \\
      学位类别： & \thesis@degree \\
      学科专业： & \thesis@major \\
      研究方向： & \thesis@researchfield \\
      所在学院： & \thesis@school \\
    \end{tabularx}

    \vfill
    {\zihao{4}\thesis@date\par}
  \end{titlepage}
  \clearpage
}

\newenvironment{cnabstract}{%
  \chapter*{摘\quad 要}
  \addcontentsline{toc}{chapter}{摘要}
  \markboth{摘要}{摘要}
}{\par}

\newcommand{\cnkeywords}[1]{%
  \par\vspace{1em}\noindent\textbf{关键词：}#1
}

\newenvironment{enabstract}{%
  \chapter*{Abstract}
  \addcontentsline{toc}{chapter}{Abstract}
  \markboth{Abstract}{Abstract}
}{\par}

\newcommand{\enkeywords}[1]{%
  \par\vspace{1em}\noindent\textbf{Keywords: }#1
}

\newenvironment{acknowledgements}{%
  \chapter*{致\quad 谢}
  \addcontentsline{toc}{chapter}{致谢}
  \markboth{致谢}{致谢}
}{\par}

\endinput
