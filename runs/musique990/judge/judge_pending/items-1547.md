Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 2 items.

=== ITEM id=8abb05a658d0381d ===
Gold sentences and facts:
Sentence 0: The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
  Fact 0.0: The Messenger is a 2002 novel by Markus Zusak.
  Fact 0.1: The Messenger won the 2003 Children's Book Council of Australia Book of the Year Award.
Sentence 1: The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
  Fact 1.0: The Book Thief is a 2013 World War II war drama film.
  Fact 1.1: The Book Thief film was directed by Brian Percival.
  Fact 1.2: The Book Thief film stars Geoffrey Rush, Emily Watson, and Sophie Nélisse.
  Fact 1.3: The Book Thief film is based on the 2005 novel The Book Thief by Markus Zusak.
  Fact 1.4: The Book Thief film was adapted by Michael Petroni.
  Fact 1.5: The Book Thief film is about a young girl living with her adoptive German family during the Nazi era.
  Fact 1.6: The young girl is taught to read by her kind-hearted foster father.
  Fact 1.7: The young girl begins 'borrowing' books and sharing them with the Jewish refugee being sheltered by her foster parents in their home.
  Fact 1.8: The Book Thief film features a musical score by Oscar-winning composer John Williams.
Sentence 2: In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last months of her life; she died in November that year. After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back again to the United Kingdom in 1986, settling in Kenley, Surrey.
  Fact 2.0: In 1937, Popper finally got a position that allowed him to emigrate to New Zealand.
  Fact 2.1: Popper became lecturer in philosophy at Canterbury University College of the University of New Zealand in Christchurch.
  Fact 2.2: Popper wrote his influential work The Open Society and its Enemies at Canterbury University College.
  Fact 2.3: In Dunedin, Popper met Professor of Physiology John Carew Eccles.
  Fact 2.4: Popper formed a lifelong friendship with John Carew Eccles.
  Fact 2.5: In 1946, after the Second World War, Popper moved to the United Kingdom to become reader in logic and scientific method at the London School of Economics.
  Fact 2.6: In 1949, Popper was appointed professor of logic and scientific method at the University of London.
  Fact 2.7: Popper was president of the Aristotelian Society from 1958 to 1959.
  Fact 2.8: Popper retired from academic life in 1969.
  Fact 2.9: Popper remained intellectually active for the rest of his life.
  Fact 2.10: In 1985, Popper returned to Austria so that his wife could have her relatives around her during the last months of her life.
  Fact 2.11: Popper's wife died in November 1985.
  Fact 2.12: After the Ludwig Boltzmann Gesellschaft failed to establish him as director of a newly founded branch researching the philosophy of science, Popper went back to the United Kingdom in 1986.
  Fact 2.13: Popper settled in Kenley, Surrey, in 1986.
Sentence 3: Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not participate in the 1952 Games.
  Fact 3.0: Thirty nations sent competitors, which was the highest number of participants at a Winter Games.
  Fact 3.1: New Zealand and Portugal took part in the Winter Olympic Games for the first time.
  Fact 3.2: Australia, Germany, and Japan returned after a 16-year absence.
  Fact 3.3: South Korea, Liechtenstein, and Turkey competed in 1948.
  Fact 3.4: South Korea, Liechtenstein, and Turkey did not participate in the 1952 Games.

Retrieved items:
<item 1>
Vinko Dvořák
He studied mathematics and physics at the Charles University in Prague, and after graduating he became an assistant to professor Ernst Mach. After obtaining his
doctorate in Prague in 1873/1874 he came to Zagreb (at the time also part of Austria-Hungary) and founded the Physics Cabinet at the Faculty of Philosophy in
1875.
</item 1>

<item 2>
Pierre Goldman
Pierre Goldman was born near the end of World War II, the illegitimate son of Alter Mojze Goldman and Janine Sochaczewska, who were active in the FTP-MOI
Resistance movement. After the liberation of France, his parents separated, and his father, in concert with a group of former FTP-MOI members, kidnapped him. At
that time, Alter said that he took Pierre so that he would not grow up in the country that had seen the elimination of so many Jews. Thereafter, he had only
sporadic contact with his mother, who returned to Poland.
</item 2>

<item 3>
The Book Thief (film)
The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based
on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during
the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered
by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
</item 3>

<item 4>
Karl Popper
In 2004, philosopher and psychologist Michel ter Hark (Groningen, The Netherlands) published a book, called Popper, Otto Selz and the rise of evolutionary
epistemology, in which he claimed that Popper took some of his ideas from his tutor, the German psychologist Otto Selz. Selz never published his ideas, partly
because of the rise of Nazism, which forced him to quit his work in 1933, and the prohibition of referring to Selz' work. Popper, the historian of ideas and his
scholarship, is criticised in some academic quarters for his rejection of Plato, Hegel and Marx.
</item 4>

<item 5>
Friedrich Hayek
Hayek's greatest intellectual debt was to Carl Menger, who pioneered an approach to social explanation similar to that developed in Britain by Bernard
Mandeville and the Scottish moral philosophers in the Scottish Enlightenment. He had a wide-reaching influence on contemporary economics, politics, philosophy,
sociology, psychology and anthropology. For example, Hayek's discussion in The Road to Serfdom (1944) about truth, falsehood and the use of language influenced
some later opponents of postmodernism.
</item 5>

<item 6>
Strasbourg
The Bibliothèque nationale et universitaire (BNU) is, with its collection of more than 3,000,000 titles, the second largest library in France after the
Bibliothèque nationale de France. It was founded by the German administration after the complete destruction of the previous municipal library in 1871 and holds
the unique status of being simultaneously a students' and a national library. The Strasbourg municipal library had been marked erroneously as "City Hall" in a
French commercial map, which had been captured and used by the German artillery to lay their guns. A librarian from Munich later pointed out "...that the
destruction of the precious collection was not the fault of a German artillery officer, who used the French map, but of the slovenly and inaccurate scholarship
of a Frenchman."
</item 6>

<item 7>
Moritz Geiger
Moritz Geiger (Frankfurt, 26 June 1880 – Seal Harbor, Maine, 9 September 1937) was a German philosopher and a disciple of Edmund Husserl. He was a member of the
Munich phenomenological school. Beside phenomenology, he dedicated himself to psychology, epistemology and aesthetics.
</item 7>

<item 8>
William Coperthwaite
William Coperthwaite attended Bowdoin College in Brunswick, Maine, where he majored in art history. His extra-curricular activities included track and pole
vaulting, and he served as vice-president of the Outing Club. He later enrolled in the innovative Putney Graduate School of Teacher Education (Antioch
University New England) Master's degree program and in 1972 was awarded a Ph.D in education from Harvard University. Coperthwaite's Harvard research examined
the process of instructing groups of students on yurt construction. His dissertation was on native Alaskan culture. One of the many yurts he built leading
student groups (in 1976 on the new campus of World College West in Marin County, California) became the subject of a student-composed song; "Yurt Fever". Its
final verse concluded with "...a person can stray all over the place, but a Yurt is always a round".
</item 8>

<item 9>
Friedrich Hayek
At the University of Vienna, Hayek earned doctorates in law and political science in 1921 and 1923 respectively; and he also studied philosophy, psychology, and
economics. For a short time, when the University of Vienna closed, Hayek studied in Constantin von Monakow's Institute of Brain Anatomy, where Hayek spent much
of his time staining brain cells. Hayek's time in Monakow's lab, and his deep interest in the work of Ernst Mach, inspired Hayek's first intellectual project,
eventually published as The Sensory Order (1952). It located connective learning at the physical and neurological levels, rejecting the "sense data"
associationism of the empiricists and logical positivists. Hayek presented his work to the private seminar he had created with Herbert Furth called the
Geistkreis.
</item 9>

<item 10>
Matej Sternen
Sternen was born in Verd, now part of the Carniolan municipality of Vrhnika, then part of the Austro-Hungarian Empire. He attended the secondary school in Krško
and attended technical school in Graz between 1888 and 1891. After finishing the school in Graz, he enrolled at the Academy of Fine Arts in Vienna. In 1897 he
left Vienna for Munich, where he studied at Anton Ažbe's private art school. He lived and worked in the Bavarian capital until Ažbe's death in 1905.
</item 10>

<item 11>
Molotov–Ribbentrop Pact
In response to the publication of the secret protocols and other secret German–Soviet relations documents in the State Department edition Nazi–Soviet Relations
(1948), Stalin published Falsifiers of History, which included the claim that, during the Pact's operation, Stalin rejected Hitler's claim to share in a
division of the world, without mentioning the Soviet offer to join the Axis. That version persisted, without exception, in historical studies, official
accounts, memoirs and textbooks published in the Soviet Union until the Soviet Union's dissolution.
</item 11>

<item 12>
Ian Brownlie
Sir Ian Brownlie (19 September 1932, Liverpool – 3 January 2010, Cairo) was a British practising barrister, specialising in international law. After an
education at Hertford College, Oxford, he was called to the Bar by Gray's Inn in 1958 and was a tenant at Blackstone Chambers from 1983 until his death on 3
January 2010. He was a member of the Communist Party until the Soviet Union's invasion of Czechoslovakia in 1968.
</item 12>

<item 13>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 13>

<item 14>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 14>

<item 15>
André Lichtenberger
André Lichtenberger (29 November 1870, Strasbourg – 23 March 1940, Paris) was a French novelist and sociologist. He held a Doctor of Letters in history. He was
the son of theologian Frédéric Auguste Lichtenberger.
</item 15>

<item 16>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 16>

<item 17>
Mother Country: Britain, the Welfare State, and Nuclear Pollution
Mother Country: Britain, the Welfare State, and Nuclear Pollution (1989) is a work of nonfiction by Marilynne Robinson that tells the story of Sellafield, a
government nuclear reprocessing plant located on the coast of the Irish Sea. The book shows how the closest village to Sellafield suffers from death and disease
due to decades of waste and radiation from the plant. "Mother Country" was a National Book Award finalist for Nonfiction in 1989. While on sabbatical in
England, Robinson's interest in the environmental ramifications of the plant began when she discovered a newspaper article detailing its hazards.
</item 17>

<item 18>
Karl Popper
He worked in street construction for a short amount of time, but was unable to cope with the heavy labour. Continuing to attend university as a guest student,
he started an apprenticeship as cabinetmaker, which he completed as a journeyman. He was dreaming at that time of starting a daycare facility for children, for
which he assumed the ability to make furniture might be useful. After that he did voluntary service in one of psychoanalyst Alfred Adler's clinics for children.
In 1922, he did his matura by way of a second chance education and finally joined the University as an ordinary student. He completed his examination as an
elementary teacher in 1924 and started working at an after-school care club for socially endangered children. In 1925, he went to the newly founded
Pädagogisches Institut and continued studying philosophy and psychology. Around that time he started courting Josefine Anna Henninger, who later became his
wife.
</item 18>

<item 19>
Lisa Tetzner
Lisa Tetzner (born in Zittau, Saxony on 10 November 1894; died on 2 July 1963 in Carona, Switzerland) was a German-born Swiss children's book writer known for
her work with fairy-tales. In 1924 she married Kurt Held, a Jewish Communist.
</item 19>

<item 20>
Milan Raspopović
Milan Raspopović received his doctoral titles in Physics and in Philosophy from University of Belgrade. His previou doctoral work was in cosmic ray physics. The
research was interrupted and then abandoned after the funding for cosmic and particle physics research, provided by the Government of Yugoslavia, came to a
halt.
</item 20>

<item 21>
David Belbin
He was born in Sheffield, Yorkshire and has lived in Nottingham since attending the University of Nottingham where he earned a degree in English Literature and
American Studies. After university, he taught English and Media Studies in Nottingham before becoming a full-time writer in 1994. Since 2002, he has worked
part-time at Nottingham Trent University, where he teaches Creative Writing.
</item 21>

<item 22>
Love and Death in a Hot Country
A Hot Country (published as Love and Death in a Hot Country in the US) was the last novel to be written by Shiva Naipaul and also his shortest in length. It was
published in 1983.
</item 22>

<item 23>
Roberto Andorno
Roberto Andorno is Associate Professor at the Faculty of Law, University of Zurich (Switzerland). He is also Research Fellow at the University's Institute of
Biomedical Ethics and Medical History. Originally from Argentina, he holds doctoral degrees in law from the Universities of Buenos Aires (1991) and Paris XII
(1994), both on topics related to the ethical and legal aspects of assisted reproductive technologies. Between 1999 and 2005 he conducted various research
projects relating to global bioethics, human dignity, and human rights at the Laval University (Quebec, Canada), and at the Universities of Göttingen and
Tübingen, in Germany.
</item 23>

<item 24>
Heinrich Mann Prize
The Heinrich Mann Prize () is an essay prize that has been awarded since 1953, first by the East German Academy of Arts, then by the Academy of Arts, Berlin.
The prize, which comes with a €8,000 purse, is given annually on 27 March, Heinrich Mann's day of birth. The laureate is selected by an independent three-member
jury which usually includes the previous year's laureate.
</item 24>

<item 25>
Friedrich Hayek
During Hayek's years at the University of Vienna, Carl Menger's work on the explanatory strategy of social science and Friedrich von Wieser's commanding
presence in the classroom left a lasting influence on him. Upon the completion of his examinations, Hayek was hired by Ludwig von Mises on the recommendation of
Wieser as a specialist for the Austrian government working on the legal and economic details of the Treaty of Saint Germain. Between 1923 and 1924 Hayek worked
as a research assistant to Prof. Jeremiah Jenks of New York University, compiling macroeconomic data on the American economy and the operations of the US
Federal Reserve.
</item 25>

<item 26>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 26>

<item 27>
Lisberg
Lisberg is a community in Bavaria, Germany. It is in the Upper Franconian district of Bamberg and a member of the administrative community
("Verwaltungsgemeinschaft") of Lisberg, lying in the Steigerwald (forest).
</item 27>

<item 28>
Friedrich Hayek
Hayek had made contact with many at the U. of Chicago in the 1940s, with Hayek's The Road to Serfdom playing a seminal role in transforming how Milton Friedman
and others understood how society works. Hayek conducted a number in influential faculty seminars while at the U. of Chicago, and a number of academics worked
on research projects sympathetic to some of Hayek's own, such as Aaron Director, who was active in the Chicago School in helping to fund and establish what
became the "Law and Society" program in the University of Chicago Law School. Hayek, Frank Knight, Friedman and George Stigler worked together in forming the
Mont Pèlerin Society, an international forum for libertarian economists. Hayek and Friedman cooperated in support of the Intercollegiate Society of
Individualists, later renamed the Intercollegiate Studies Institute, an American student organisation devoted to libertarian ideas.
</item 28>

<item 29>
Friedrich Hayek
Friedrich Hayek CH (German: [ˈfʁiːdʁɪç ˈaʊ̯ɡʊst ˈhaɪ̯ɛk]; 8 May 1899 – 23 March 1992), born in Austria-Hungary as Friedrich August von Hayek and frequently
referred to as F. A. Hayek, was an Austrian and British economist and philosopher best known for his defense of classical liberalism. Hayek shared the 1974
Nobel Memorial Prize in Economic Sciences with Gunnar Myrdal for his "pioneering work in the theory of money and economic fluctuations and ... penetrating
analysis of the interdependence of economic, social and institutional phenomena."
</item 29>

<item 30>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 30>

<item 31>
Hölderlinturm
The Hölderlinturm (English: Hölderlin Tower) is a building located in Tübingen, Germany that served as the place of residence and death in the final years of
poet Friedrich Hölderlin. He lived there from May 3, 1807 until his death in 1843. The building is located on the Neckar riverfront and is one of the most
popularly known sites in Tübingen.
</item 31>

<item 32>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 32>

<item 33>
Philip Hallie
Philip Paul Hallie (1922–1994) was an author, philosopher and professor at Wesleyan University for 32 years. During World War II he served in the US Army. His
degrees were from Harvard, Oxford (where he was a Rhodes Scholar at Jesus College from 1949 to 1951) and Grinnell College.
</item 33>

<item 34>
Alexander Gerschenkron
Born in Odessa, then part of the Russian Empire, Gerschenkron fled the country during the Russian Civil War in 1920 to Austria, where he attended the University
of Vienna, earning a doctorate in 1928. After the Anschluss in 1938, he emigrated to the United States.
</item 34>

<item 35>
Reed Wickner
Reed Wickner graduated from Cornell University with a B.A. degree in 1962. He then went to medical school at Georgetown University and received his M.D. degree
in 1966. He is a member of the National Academy of Sciences (NAS), the American Academy of Arts and Sciences [(AAAS)], and the American Academy of Microbiology,
and has been a fellow of the American Association for the Advancement of Science. He is (as of 2012) Chief of the Laboratory of Biochemistry and Genetics at the
National Institute of Diabetes & Digestive & Kidney Diseases, part of the National Institutes of Health. His research interests pertain to prions and amyloid
diseases.
</item 35>

<item 36>
Trotta (film)
Trotta is a 1971 West German film directed by Johannes Schaaf. It is based on the 1938 novel "Die Kapuzinergruft" ("The Emperor's Tomb") by Austrian author
Joseph Roth. It was chosen as West Germany's official submission to the 45th Academy Awards for Best Foreign Language Film, but did not manage to receive a
nomination. It was also entered into the 1972 Cannes Film Festival.
</item 36>

<item 37>
Friedrich Hayek
From 1962 until his retirement in 1968, he was a professor at the University of Freiburg, West Germany, where he began work on his next book, Law, Legislation
and Liberty. Hayek regarded his years at Freiburg as "very fruitful". Following his retirement, Hayek spent a year as a visiting professor of philosophy at the
University of California, Los Angeles, where he continued work on Law, Legislation and Liberty, teaching a graduate seminar by the same name and another on the
philosophy of social science. Primary drafts of the book were completed by 1970, but Hayek chose to rework his drafts and finally brought the book to
publication in three volumes in 1973, 1976 and 1979.
</item 37>

<item 38>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 38>

<item 39>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 39>

<item 40>
Christian Ackermann
Christian Ackermann was born in Königsberg. He worked in Riga, Stockholm, and Gdańsk, before becoming active in Tallinn from about 1672 until his death in 1710.
In 1675, Ackermann moved to Tallinn and acquired his own workshop. He probably died either in 1710 or a short time later from plague.
</item 40>

<item 41>
Spyrydon Lytvynovych
Spyrydon Lytvynovych was born on 6 December 1810 in Nadrichne, in Berezhany Raion, in Austrian Galicia (present-day Ukraine). He graduated of philosophy and
theology at the University of Lviv. He was ordained priest on 19 July 1835 and returned to Galicia where he served as preached and teacher of religion. In
February 1848 he was appointed as Greek Catholic pastor of the St. Barbara parish in Wien. Soon after he was appointed honorary Canon, and in 1852 he became the
first rector of the newly established Greek Catholic seminary.
</item 41>

<item 42>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 42>

<item 43>
Hans Münstermann
Hans Münstermann (born 1947 in Arnhem) is a Dutch novelist, writer of almost a dozen novels. About half of them form a generational novel sequence that follows
the life of a baby boomer named Andreas Klein, the son of a Dutch mother and a German man. His 2006 novel, "De Bekoring", the fifth in that series, won the AKO
Literatuurprijs in 2006; the sixth, "Ik kom je halen als het zomer is", was published in 2010. Münstermann has a doctorate in theatrical studies and has worked
at an academy in Maastricht since the 1980s, and from 1990 to 1995 he was a coordinator in actor training. He has also written a number of novels together with
Jacques Hendrikx, under the pseudonym Jan Tetteroo.
</item 43>

<item 44>
Friedrich Hayek
On his mother's side, Hayek was second cousin to the philosopher Ludwig Wittgenstein. His mother often played with Wittgenstein's sisters, and had known Ludwig
well. As a result of their family relationship, Hayek became one of the first to read Wittgenstein's Tractatus Logico-Philosophicus when the book was published
in its original German edition in 1921. Although Hayek met Wittgenstein on only a few occasions, Hayek said that Wittgenstein's philosophy and methods of
analysis had a profound influence on his own life and thought. In his later years, Hayek recalled a discussion of philosophy with Wittgenstein, when both were
officers during World War I. After Wittgenstein's death, Hayek had intended to write a biography of Wittgenstein and worked on collecting family materials; and
he later assisted biographers of Wittgenstein.
</item 44>

<item 45>
Johann Grabbe
A child prodigy, he became a member of the Bückeburg Court choir at 11, learned the organ from Cornelius Conradus, succeeded him as organist, and was then, like
Heinrich Schütz, awarded a scholarship to study with Giovanni Gabrieli in Venice. While there, Grabbe published his "Primo libro" of madrigals as his graduation
thesis.
</item 45>

<item 46>
Eugene Paul Nassar
Eugene Paul Nassar (20 June 1935 - 7 April 2017), was Professor of English Emeritus of Utica College, Utica, New York, the author of several books of literary
criticism in the close analysis tradition of his teachers, John Crowe Ransom at Kenyon College, Christopher Ricks at Oxford University, Arthur Mizener of
Cornell University, and his critical model and mentor, Cleanth Brooks. He wrote long studies of the figural images in Wallace Stevens, the lyric passages in The
Cantos of Ezra Pound, and of Hart Crane’s The Bridge, along with numerous essays in criticism of poems, drama and fiction. He also edited an anthology of the
illustrations to Dante’s “Inferno,” various essays in sociological criticism, essays and reviews in many journals, and several books. He held the Rhodes
Scholarship and a Fellowship from the National Endowment for the Humanities. Professor Nassar wrote a memoir of growing up in a Lebanese Christian family in the
Italian-American neighborhood of East Utica, NY, entitled "Wind of the Land". Dr. Nassar was founder and former Director of the Ethnic Heritage Studies Center
at Utica College.
</item 46>

<item 47>
Reicholzheim
Reicholzheim is a town in Baden-Württemberg in Germany. It is located in the Tauber valley at the foothills of the Odenwald and the quiet forests of the
Spessart on the banks of the Tauber river near the mouth of the Tauber into the Main river. Reicholzheim had 1,450 inhabitants in 2003.
</item 47>

<item 48>
Karl Popper
After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back
again to the United Kingdom in 1986, settling in Kenley, Surrey.
</item 48>

<item 49>
Frankfurt
Frankfurt hosts two universities and several specialist schools. The two business schools are Goethe University Frankfurt's Goethe Business School and Frankfurt
School of Finance & Management.
</item 49>

<item 50>
A. Carl Helmholz
Helmholz was born in Evanston, Illinois on May 24, 1915. He attended the Shattuck School military academy in Faribault, Minnesota, following which he went to
Harvard University for his undergraduate education. In 1936, Helmholz won a fellowship to study at the Cambridge University for one year. On the advice of his
family neighbour and future Nobel laureate Luis Alvarez, Helmolz moved to the University of California, Berkeley for his graduate education.
</item 50>

<item 51>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 51>

<item 52>
William Alfred
William Alfred (August 16, 1922 – May 20, 1999) was a playwright and Professor of English literature at Harvard University. He was born in Brooklyn, New York,
and served in the Army tank corps and quartermaster's corps in World War II. He received a B.A. from Brooklyn College in 1948, and received an M.A. in English
from Harvard in 1949. He earned his Ph.D. at Harvard in 1954. He began teaching at Harvard that same year and was appointed full professor in 1963, and in 1980
named Abbott Lawrence Lowell Professor of the Humanities. He retired in 1991.
</item 52>

<item 53>
Andrew Szanton
A 1985 graduate of Princeton University, Andrew Szanton worked for several years as an oral historian for the Smithsonian Institution before becoming an author.
It was through the Smithsonian that Szanton first encountered the Hungarian-American Eugene Wigner, a famously modest man who had always resisted entreaties to
write his memoirs. Reminded of his own mortality by the raft of old friends and colleagues dying, Dr. Wigner agreed to write his memoir, with Szanton assisting.
The result was "The Recollections of Eugene P. Wigner".
</item 53>

<item 54>
Friedrich Hayek
During World War II, Hayek began the ‘Abuse of Reason’ project. His goal was to show how a number of then-popular doctrines and beliefs had a common origin in
some fundamental misconceptions about the social science. In his philosophy of science, which has much in common with that of his good friend Karl Popper, Hayek
was highly critical of what he termed scientism: a false understanding of the methods of science that has been mistakenly forced upon the social sciences, but
that is contrary to the practices of genuine science. Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification
with the associationists' false view that all scientific explanations are simple two-variable linear relationships.
</item 54>

<item 55>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 55>

<item 56>
Helmut Schmidt University
The Helmut Schmidt University (), located in Hamburg, Germany, is a German military educational establishment that was founded in 1973 at the initiative of the
then-Federal Minister of Defence, Helmut Schmidt. Originally known as the "University of the Bundeswehr Hamburg" ("Universität der Bundeswehr"), its complete
official name today is "Helmut-Schmidt-Universität/Universität der Bundeswehr Hamburg". Teaching first started in Autumn of 1973. It is one of two universities
that were established by the Bundeswehr to train and educate its future and existing officers.
</item 56>

<item 57>
Pig Island (novel)
Pig Island is a novel by British writer Mo Hayder, first published in 2006. The novel is nominally a thriller which mixes elements of the detective novel with
more overt horror influences. It reached number 8 on the "Sunday Times" bestseller lists, the author's highest position to date.
</item 57>

<item 58>
Beringer's Lying Stones
Beringer's Lying Stones ("Lügensteine") are pieces of limestone carved into the shape of various animals, discovered in 1725 by Professor Johann Bartholomeus
Adam Beringer, Dean of the Faculty of Medicine at the University of Würzburg. Beringer believed them to be fossils, and because some of them also bore the name
of God in Hebrew, suggested that they might be of divine origin. In fact, he was the victim of a hoax, perpetrated on him by his colleagues ex-Jesuit J. Ignatz
Roderick, Professor of Geography and Mathematics, and Johann Georg von Eckhart, privy counselor and university librarian. Upon discovering the truth, Beringer
took his hoaxers to court, and the scandal that followed left all three of them in disgrace.
</item 58>

<item 59>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 59>

<item 60>
Thuringia
In July 2013, there were 41,000 non-Germans by citizenship living in Thuringia (1.9% of the population − among the smallest proportions of any state in
Germany). Nevertheless, the number rose from 33,000 in July 2011, an increase of 24% in only two years. About 4% of the population are migrants (including
persons that already received the German citizenship). The biggest groups of foreigners by citizenship are (as of 2012): Russians (3,100), Poles (3,000),
Vietnamese (2,800), Turks (2,100) and Ukrainians (2,000). The amount of foreigners varies between regions: the college towns Erfurt, Jena, Weimar and Ilmenau
have the highest rates, whereas there are almost no migrants living in the most rural smaller municipalities.
</item 60>

<item 61>
Imperial Palace (novel)
Published in 1930, the year before Bennett's death, the novel follows the daily workings of a hotel modelled on the Savoy Hotel in London. The central
character, Evelyn Orcham, is the director of the hotel.
</item 61>

<item 62>
Frédéric Chopin
In September 1828 Chopin, while still a student, visited Berlin with a family friend, zoologist Feliks Jarocki, enjoying operas directed by Gaspare Spontini and
attending concerts by Carl Friedrich Zelter, Felix Mendelssohn and other celebrities. On an 1829 return trip to Berlin, he was a guest of Prince Antoni
Radziwiłł, governor of the Grand Duchy of Posen—himself an accomplished composer and aspiring cellist. For the prince and his pianist daughter Wanda, he
composed his Introduction and Polonaise brillante in C major for cello and piano, Op. 3.
</item 62>

<item 63>
Engleby
Engleby is a novel by the author Sebastian Faulks. It tells the tale of a working-class boy who wins a place at an esteemed university and becomes a suspect in
a murder investigation after the disappearance of a girl from a nearby college.
</item 63>

<item 64>
Taito Kantonen
Taito A. Kantonen (24 April 1900 in Karstula, Finland – 26 April 1993 in Springfield, Ohio, United States) was a theologian. At the age of 3 he moved to the
United States, where he later attended Harvard University and received a degree in theology. He wrote many books including "Man in the Eyes of God".
</item 64>

<item 65>
Simon Blackburn
He retired as the professor of philosophy at the University of Cambridge in 2011, but remains a distinguished research professor of philosophy at the University
of North Carolina at Chapel Hill, teaching every fall semester. He is also a Fellow of Trinity College, Cambridge, and a member of the professoriate of New
College of the Humanities. He was previously a Fellow of Pembroke College, Oxford and has also taught full-time at the University of North Carolina as an Edna
J. Koury Professor. He is a former president of the Aristotelian Society, having served the 2009–2010 term. He was elected a Fellow of the British Academy in
2002 and a Foreign Honorary Fellow of the American Academy of Arts & Sciences in 2008.
</item 65>

<item 66>
Natalie Horler
Natalie Horler was born in Bonn, North Rhine-Westphalia, Germany to British parents who had moved to Germany in 1980. Her father, David Horler, is a jazz
musician and her mother, Christine, is a foreign languages teacher. Horler grew up with her 2 siblings. Natalie soon began singing jazz songs in her father's
studio as well as songs from Disney movies.
</item 66>

<item 67>
Martin J. Silverstein
Silverstein was born in New York City in 1954 and grew up in Elizabeth, New Jersey and Lower Merion Township, Pennsylvania. He received a B.A. in Political
Science from Rutgers University-New Brunswick in 1976, a J.D. from Temple University Beasley School of Law (senior member of Law Review) in 1979, and an LL.M.
from the University of Pennsylvania Law School in 2008 .
</item 67>

<item 68>
Hochschule für die Wissenschaft des Judentums
Hochschule für die Wissenschaft des Judentums, or Higher Institute for Jewish Studies, was a rabbinical seminary, established in Berlin in 1872 and closed down
by the Nazi government of Germany in 1942. Upon the order of the government, the name was officially changed (1883–1923 and 1933–42) to Lehranstalt für die
Wissenschaft des Judentums.
</item 68>

<item 69>
Heinrich Gross (rabbi)
Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a
pupil in rabbinical literature of Judah Aszod.
</item 69>

<item 70>
James T. Schleifer
James Thomas Schleifer is an American historian, and emeritus Dean of the Mother Irene Gill Memorial Library, and professor at the College of New Rochelle.
</item 70>

<item 71>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 71>

<item 72>
Stefan Lehner
From 1978–2004 he lived and worked in Fribourg (Switzerland), and also studied Philosophy, Mathematics, Language and Communication Coach in Enterprises, and was
member of the Committee of the Art Laboratory Belluard Bollwerk International.
</item 72>

<item 73>
Adolf Rudnicki
Adolf Rudnicki, born Aron Hirschhorn (February 19, 1912, Warsaw − November 14, 1990, Warsaw) was a Polish author and essayist, best known for his works about
The Holocaust and the Jewish resistance in Poland during World War II.
</item 73>

<item 74>
Westminster Abbey
Until the 19th century, Westminster was the third seat of learning in England, after Oxford and Cambridge. It was here that the first third of the King James
Bible Old Testament and the last half of the New Testament were translated. The New English Bible was also put together here in the 20th century. Westminster
suffered minor damage during the Blitz on 15 November 1940.
</item 74>

<item 75>
Henry William Stiegel
Stiegel was the eldest of six children born to John Frederick and Dorothea Elizabeth Stiegel in the Free Imperial City of Cologne. He immigrated to British
North America in 1750 with his mother and younger brother, Anthony (his father and other siblings had died). The Stiegels sailed on a ship known as the "Nancy",
and arrived in Philadelphia, Pennsylvania on August 31, 1750.
</item 75>

<item 76>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 76>

<item 77>
Vilhelm Aubert
Vilhelm Aubert was born in Kristiania in 1922. He was the older brother of mathematician Karl Egil Aubert, born 1924. Vilhelm Aubert enrolled at the University
of Oslo in 1940, the same year as Norway was invaded by Germany as a part of the Second World War. Aubert became a member of the illegal intelligence
organization XU.
</item 77>

<item 78>
Karl Popper
In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University
College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the
Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to
become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific
method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he
remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last
months of her life; she died in November that year.
</item 78>

<item 79>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 79>

<item 80>
Bruce Chadwick
Bruce Chadwick spent 23 years as a journalist with the New York Daily News before earning a doctorate in American history in 1994 at Rutgers University, where
he now teaches part-time. Bruce Chadwick is also known as the world’s greatest professor.
</item 80>

<item 81>
Storck Barracks
Storck Barracks/Illesheim Kaserne is a United States Army facility adjacent to Illesheim, Germany, located about 15 miles northwest of Ansbach (Bavaria), about
240 miles south-southwest of Berlin.
</item 81>

<item 82>
Łódź Ghetto
The Łódź Ghetto or Litzmannstadt Ghetto (after the Nazi German name of Łódź) was a World War II ghetto established by the Nazi German authorities for Polish
Jews and Roma following the 1939 invasion of Poland. It was the second-largest ghetto in all of German-occupied Europe after the Warsaw Ghetto. Situated in the
city of Łódź, and originally intended as a preliminary step upon a more extensive plan of creating the "Judenfrei" province of Warthegau, the ghetto was
transformed into a major industrial centre, manufacturing war supplies for Nazi Germany and especially for the German Army. The number of people incarcerated in
it was augmented further by the Jews deported from the Third Reich territories.
</item 82>

<item 83>
Klaus Mehnert
Klaus Mehnert (October 10, 1906, Moscow, Russia – January 2, 1984, Freudenstadt, Germany) was a globetrotting German political scientist and a journalist. As a
scholar, he was a prolific author; as a journalist, he practiced in the USSR as a correspondent, in China as a publisher, and in Germany. He was a professor at
two American universities before World War II. In the late 1970s he authored several books on recent youth led political movements (youth movements) in various
Western countries.
</item 83>

<item 84>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 84>

<item 85>
Emmi Pikler
Pikler's third teacher was her own husband, a mathematician and educator through whose experiences she was confirmed in its development physiological
considerations. They decided together, at the birth of her first child, to allow the child freedom of movement and to await her development patiently. At first
they lived in Trieste and later in Budapest. In 1935 Pikler qualified as a pediatrician in Hungary. Their goal was to promote the healthy development of the
child. From the experience with her daughter, she knew that a child must not be stimulated to movement and to games and that every detail in dealing with the
child and their environment is important. Pikler wrote and gave lectures about the care and upbringing of infants and young children. She published her first
book for parents in 1940 and it went through several editions in Hungary and other countries. The ten years that she worked as a family doctor were difficult
for them not only because the family was Jewish, but also because her husband was in prison for political reasons from 1936 to 1945. With the help of the
parents of the children she cared for, she and her family survived the persecution of Jews during World War II.
</item 85>

<item 86>
Peter Strudel
In 1726, however, a re-establishment took place through Jakob van Schuppen as "K.k. Hofacademie of the painters, sculptor and architecture", which still exists.
Peter Strudel is considered as a founder of the oldest art academy of central Europe, the Academy of Fine Arts Vienna. One year before the death of Strudel, the
"Strudelhof" included a plague house, where those afflicted by the epidemic were treated and quarantined.
</item 86>

<item 87>
Friedrich Hayek
With the help of Mises, in the late 1920s Hayek founded and served as director of the Austrian Institute for Business Cycle Research, before joining the faculty
of the London School of Economics (LSE) in 1931 at the behest of Lionel Robbins. Upon his arrival in London, Hayek was quickly recognised as one of the leading
economic theorists in the world, and his development of the economics of processes in time and the co-ordination function of prices inspired the ground-breaking
work of John Hicks, Abba Lerner, and many others in the development of modern microeconomics.
</item 87>

<item 88>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 88>

<item 89>
Darko Suvin
He is best known for several major works of criticism and literary history devoted to science fiction. He was editor of "Science-Fiction Studies" (later
respelled as "Science Fiction Studies") from 1973 to 1980. After his retirement from McGill in 1999, he has lived in Lucca, Italy. He is a Fellow of the Royal
Society of Canada (Academy of Humanities and Social Sciences).
</item 89>

<item 90>
Marc H. Ellis
Marc H. Ellis (born 1952) is an American author, liberation theologian, and a retired University Professor of Jewish Studies, Professor of History and Director
of the Center for Jewish Studies at Baylor University. He is currently visiting professor of several international universities, including the University of
Innsbruck, Austria and the United Nations University for Peace, Costa Rica.
</item 90>

<item 91>
Freystadt
Freystadt is a town in the district of Neumarkt in Bavaria, Germany. It is situated near the Rhine-Main-Danube Canal, 14 km southwest of Neumarkt in der
Oberpfalz, and 33 km southeast of Nuremberg.
</item 91>

<item 92>
Graham Higman
Higman was born in Louth, Lincolnshire and attended Sutton High School, Plymouth, winning a scholarship to Balliol College, Oxford. In 1939 he co-founded The
Invariant Society, the student mathematics society, and earned his DPhil from the University of Oxford in 1941. His thesis, "The units of group-rings", was
written under the direction of J. H. C. Whitehead.
</item 92>

<item 93>
Blumberg
Doggererz mine was reopened and ore extracted once again from 1934 to 1942, the time of the National Socialist German Workers' Party, Nazi Germany. In Nazi
Germany itself and throughout German-occupied Europe the use of Forced labour under German rule during World War II was widespread, and Blumberg has a memorial
honoring these workers as also in Doggererz AG "Zwangsarbeiter" were used as miners.
</item 93>

<item 94>
David Rabeeya
David Rabeeya is an Iraqi Jew born in Baghdad, Iraq. He and his family later moved to Israel in about 1951. In about 1970, he moved to the United States. Over
the years, Dr. Rabeeya has taught countless students, in all schooling environments-high school, university, and elementary school. He has grown to accept all
different cultures and religions over his lifetime, as an Arab Jew. A prolific author, Dr. Rabeeya has written many books on many subjects, but they tend to
focus on the Middle East and the relationship between Jews and other groups. He currently works as a teacher for Middle and High School students.
</item 94>

<item 95>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 95>

<item 96>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 96>

<item 97>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 97>

<item 98>
Abraham Lavender
Abraham D. Lavender (born 1940) is a professor of Sociology at Florida International University in Miami, Florida, where his special areas of interest include
ethnic relations, Judaica, political sociology, urban sociology, the sociology of sexuality, and social deviance. He is Editor in Chief of the 'Journal of
Spanish, Portuguese, and Italian Crypto Jews', and is past president of the Society for Crypto-Judaic Studies. He has previously been a professor of sociology
at St. Mary's College in Maryland, and at the University of Miami. He has taught at FIU since 1990.
</item 98>

<item 99>
Aurel Braun
Aurel Braun is Professor of International Relations and Political Science at the University of Toronto. He is also a senior member of the Centre for Eurasian,
Russian and East European Studies and of the Centre for International Studies, and a Fellow and Senator of Trinity College at the University of Toronto. Braun
has twice been appointed a Visiting Scholar at the Hoover Institution, Stanford University. Braun received his Ph.D. in international relations from the London
School of Economics (London, England). He is a Canadian citizen.
</item 99>

<item 100>
Tony Mulder
He was born in Rotterdam in 1955, and his family emigrated to Australia in 1957. He studied political science at the University of Tasmania.
</item 100>
=== END ITEM id=8abb05a658d0381d ===

=== ITEM id=ecd9736d0fe153a8 ===
Gold sentences and facts:
Sentence 0: Alfred Kurella (May 2, 1895 – June 12, 1975) was a German author and functionary of the Socialist Unity Party of Germany (SED) in East Germany.
  Fact 0.0: Alfred Kurella was born on May 2, 1895.
  Fact 0.1: Alfred Kurella died on June 12, 1975.
  Fact 0.2: Alfred Kurella was a German author.
  Fact 0.3: Alfred Kurella was a functionary of the Socialist Unity Party of Germany (SED) in East Germany.
Sentence 1: Heinz-Josef Große was a 34-year-old East German (GDR) construction worker who was shot and killed on 29 March 1982 by GDR border guards on the Inner German border at Schifflersgrund, near Bad Sooden-Allendorf.
  Fact 1.0: Heinz-Josef Große was a 34-year-old East German (GDR) construction worker.
  Fact 1.1: Heinz-Josef Große was shot and killed on 29 March 1982.
  Fact 1.2: Heinz-Josef Große was shot and killed by GDR border guards on the Inner German border at Schifflersgrund, near Bad Sooden-Allendorf.
Sentence 2: East German literature is the literature produced in East Germany from the time of the Soviet occupation in 1945 until the end of the communist government in 1990. The literature of this period was heavily influenced by the concepts of socialist realism and controlled by the communist government. As a result, the literature of the German Democratic Republic (East Germany) was for decades dismissed as nothing more than "Boy meet Tractor literature", but its study is now considered a legitimate field. Because of its language, the literature is more accessible to western scholars and is considered to be one of the most reliable, if not the most reliable, sources about East Germany.
  Fact 2.0: East German literature is the literature produced in East Germany from the time of the Soviet occupation in 1945 until the end of the communist government in 1990.
  Fact 2.1: East German literature was heavily influenced by the concepts of socialist realism.
  Fact 2.2: East German literature was controlled by the communist government.
  Fact 2.3: East German literature was for decades dismissed as nothing more than "Boy meet Tractor literature".
  Fact 2.4: The study of East German literature is now considered a legitimate field.
  Fact 2.5: East German literature is more accessible to western scholars because of its language.
  Fact 2.6: East German literature is considered to be one of the most reliable, if not the most reliable, sources about East Germany.

Retrieved items:
<item 1>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 1>

<item 2>
ISO 3166-2:AL
ISO 3166-2:AL is the entry for Albania in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 2>

<item 3>
William Alfred
William Alfred (August 16, 1922 – May 20, 1999) was a playwright and Professor of English literature at Harvard University. He was born in Brooklyn, New York,
and served in the Army tank corps and quartermaster's corps in World War II. He received a B.A. from Brooklyn College in 1948, and received an M.A. in English
from Harvard in 1949. He earned his Ph.D. at Harvard in 1954. He began teaching at Harvard that same year and was appointed full professor in 1963, and in 1980
named Abbott Lawrence Lowell Professor of the Humanities. He retired in 1991.
</item 3>

<item 4>
Konrad Adenauer
Konrad Hermann Joseph Adenauer (German: (ˈkɔnʁaːt ˈhɛɐ̯man ˈjoːzəf ˈaːdəˌnaʊ̯ɐ) (listen); 5 January 1876 -- 19 April 1967) was a German statesman who served as
the first Chancellor of the Federal Republic of Germany (West Germany) from 1949 to 1963. He led his country from the ruins of World War II to a productive and
prosperous nation that forged close relations with France, the United Kingdom and the United States. During his years in power West Germany achieved democracy,
stability, international respect and economic prosperity (``Wirtschaftswunder '', German for`` economic miracle''). He was the first leader of the Christian
Democratic Union (CDU), a Christian Democratic party that under his leadership became one of the most influential parties in the country.
</item 4>

<item 5>
Klaus Mehnert
Klaus Mehnert (October 10, 1906, Moscow, Russia – January 2, 1984, Freudenstadt, Germany) was a globetrotting German political scientist and a journalist. As a
scholar, he was a prolific author; as a journalist, he practiced in the USSR as a correspondent, in China as a publisher, and in Germany. He was a professor at
two American universities before World War II. In the late 1970s he authored several books on recent youth led political movements (youth movements) in various
Western countries.
</item 5>

<item 6>
Gerd Ludwig
Gerd Ludwig (birth name Gerhard Erich Ludwig, born March 17, 1947 in Alsfeld, Hesse, Germany) is a German-American documentary photographer and photojournalist.
</item 6>

<item 7>
Alfred Adam
Alfred Adam (4 April 1908 – 7 May 1982) was a French stage and film character actor, who usually played weak or villainous roles.
</item 7>

<item 8>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 8>

<item 9>
Kalldrun
Kalldrun (also known as Kaldrun) is a settlement in the former Qendër municipality, Shkodër County, northern Albania. At the 2015 local government reform it
became part of the municipality Malësi e Madhe. It has a population of 554.
</item 9>

<item 10>
Alfred Kurella
Alfred Kurella (May 2, 1895 – June 12, 1975) was a German author and functionary of the Socialist Unity Party of Germany (SED) in East Germany.
</item 10>
=== END ITEM id=ecd9736d0fe153a8 ===
