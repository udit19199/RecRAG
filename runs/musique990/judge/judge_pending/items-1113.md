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

This file has 3 items.

=== ITEM id=8a5a1117a7107e02 ===
Gold sentences and facts:
Sentence 0: Chaya Mushka Schneersohn was the daughter of Rabbi Dovber Schneuri, the second Rebbe of the Chabad Hasidic movement, and the wife of Rabbi Menachem Mendel Schneersohn the third Rebbe.
  Fact 0.0: Chaya Mushka Schneersohn was the daughter of Rabbi Dovber Schneuri.
  Fact 0.1: Rabbi Dovber Schneuri was the second Rebbe of the Chabad Hasidic movement.
  Fact 0.2: Chaya Mushka Schneersohn was the wife of Rabbi Menachem Mendel Schneersohn.
  Fact 0.3: Rabbi Menachem Mendel Schneersohn was the third Rebbe.
Sentence 1: "Rebbetzin" Menucha Rochel Slonim (1798–1888) was a daughter of Rabbi Dovber Schneuri, the second Rebbe of the Chabad Hasidic dynasty. She is regarded a matriarch to the Chabad dynasty as well as Hebron's Jewish population in general.
  Fact 1.0: Menucha Rochel Slonim (1798–1888) was called "Rebbetzin".
  Fact 1.1: Menucha Rochel Slonim was a daughter of Rabbi Dovber Schneuri.
  Fact 1.2: Rabbi Dovber Schneuri was the second Rebbe of the Chabad Hasidic dynasty.
  Fact 1.3: Menucha Rochel Slonim is regarded as a matriarch to the Chabad dynasty.
  Fact 1.4: Menucha Rochel Slonim is regarded as a matriarch to Hebron's Jewish population in general.

Retrieved items:
<item 1>
Torah Temimah Primary School
The (Avigdor Hirsch) Torah Temimah Primary School, located in the former Dollis Hill Synagogue, is a one form entry Voluntary Aided maintained primary school in
the London Borough of Brent. It is a strictly Orthodox Jewish single-sex primary school for up to 204 boys aged 3–11. The school includes a Nursery.
</item 1>

<item 2>
Dolores Zohrab Liebmann
Dolores Zohrab Liebmann (January 13, 1896 in Istanbul, Ottoman Empire – September 15, 1991 in New York City, US) was an American philanthropist of Armenian
descent born in the Ottoman Empire. She established the Dolores Zohrab Liebmann Fund, which distributes fellowships to graduate students.
</item 2>

<item 3>
Shield of Solomon
Shield of Solomon is a documentary by Igal Hecht and Chutzpa Productions about the story of four War in Darfur refugees who have found sanctuary in the Jewish
state of Israel.
</item 3>

<item 4>
Evelyn Einstein
Evelyn Einstein (28 March 1941 – 13 April 2011) was the adopted daughter of Hans Albert Einstein, the son of Albert Einstein.
</item 4>

<item 5>
Frédéric Chopin
In 1836, at a party hosted by Marie d'Agoult, Chopin met the French author George Sand (born [Amantine] Aurore [Lucile] Dupin). Short (under five feet, or 152
cm), dark, big-eyed and a cigar smoker, she initially repelled Chopin, who remarked, "What an unattractive person la Sand is. Is she really a woman?" However,
by early 1837 Maria Wodzińska's mother had made it clear to Chopin in correspondence that a marriage with her daughter was unlikely to proceed. It is thought
that she was influenced by his poor health and possibly also by rumours about his associations with women such as d'Agoult and Sand. Chopin finally placed the
letters from Maria and her mother in a package on which he wrote, in Polish, "My tragedy".
</item 5>

<item 6>
Chaim Herzog
Major-General Chaim Herzog (; 17 September 1918 – 17 April 1997) was an Israeli politician, general, lawyer and author who served as the sixth President of
Israel between 1983 and 1993. Born in Belfast and raised predominantly in Dublin, the son of Ireland's Chief Rabbi Yitzhak HaLevi Herzog, he emigrated to
Mandatory Palestine in 1935 and served in the Haganah Jewish paramilitary group during the 1936–39 Arab revolt. In the British Army during World War II,
latterly as an officer, he received the nickname "Vivian" because the British could not pronounce "Chaim". He returned to Palestine after the war and, following
the end of the British Mandate and Israel's Declaration of Independence in 1948, operated in the battles for Latrun during the 1948 Arab–Israeli War. He retired
from the Israel Defence Forces in 1962 with the rank of Major-General.
</item 6>

<item 7>
Jews
Subsequent studies carried out by Feder et al. confirmed the large portion of non-local maternal origin among Ashkenazi Jews. Reflecting on their findings
related to the maternal origin of Ashkenazi Jews, the authors conclude "Clearly, the differences between Jews and non-Jews are far larger than those observed
among the Jewish communities. Hence, differences between the Jewish communities can be overlooked when non-Jews are included in the comparisons."
</item 7>

<item 8>
Ashkenazi Jews
A 2010 study by Bray et al., using SNP microarray techniques and linkage analysis found that when assuming Druze and Palestinian Arab populations to represent
the reference to world Jewry ancestor genome, between 35 to 55 percent of the modern Ashkenazi genome can possibly be of European origin, and that European
"admixture is considerably higher than previous estimates by studies that used the Y chromosome" with this reference point. Assuming this reference point the
linkage disequilibrium in the Ashkenazi Jewish population was interpreted as "matches signs of interbreeding or 'admixture' between Middle Eastern and European
populations". On the Bray et al. tree, Ashkenazi Jews were found to be a genetically more divergent population than Russians, Orcadians, French, Basques,
Italians, Sardinians and Tuscans. The study also observed that Ashkenazim are more diverse than their Middle Eastern relatives, which was counterintuitive
because Ashkenazim are supposed to be a subset, not a superset, of their assumed geographical source population. Bray et al.
</item 8>

<item 9>
Roza Eskenazi
Eskenazi was born Sarah Skinazi to an impoverished Sephardic Jewish family in Istanbul, in the Constantinople Vilayet of the Ottoman Empire. Throughout her
career she hid her real date of birth, and claimed to have been born in 1910. In fact, she was at least a decade older, and was likely born sometime between
1895 and 1897. Her father, Avram Skinazi, was a rag dealer. In addition to Roza, he and his wife Flora had two sons, Nisim, the eldest, and Sami.
</item 9>

<item 10>
Menucha Rochel Slonim
"Rebbetzin" Menucha Rochel Slonim (1798–1888) was a daughter of Rabbi Dovber Schneuri, the second Rebbe of the Chabad Hasidic dynasty. She is regarded a
matriarch to the Chabad dynasty as well as Hebron's Jewish population in general.
</item 10>

<item 11>
Book of Ruth
The Book of Ruth (Hebrew: מגילת רות ‎, Megilath Ruth, ``the Scroll of Ruth '', one of the Five Megillot) is included in the third division, or the Writings
(Ketuvim), of the Hebrew Bible; in most Christian canons it is treated as a history book and placed between Judges and 1 Samuel, as it is set`` in the days when
the judges judged'', although the Syriac Christian tradition places it later, between Ecclesiastes and the Song of Songs. It is named after its central figure,
Ruth the Moabitess, the great - grandmother of David.
</item 11>

<item 12>
Melville J. Herskovits
Melville Jean Herskovits (September 10, 1895 – February 25, 1963) was an American anthropologist who helped establish African and African-American studies in
American academia. He is known for exploring the cultural continuity from African cultures as expressed in African-American communities. He worked with his wife
Frances (Shapiro) Herskovits, also an anthropologist, in the field in South America, the Caribbean and Africa. They jointly wrote several books and monographs
together.
</item 12>

<item 13>
Rebecca
Rebecca appears in the Hebrew Bible as the wife of Isaac and the mother of Jacob and Esau. According to biblical tradition, Rebecca was the daughter of Bethuel
the Aramean from Paddan Aram, also called Aram - Naharaim, and sister of Laban the Aramean. She was the grand daughter of Milcah (Sarah's sister according to
Talmudic teachings) and Nahor (brother of Abraham). Rebecca and Isaac were one of the four couples that some believe are buried in the Cave of the Patriarchs,
the other three being Adam and Eve, Abraham and Sarah, and Jacob and Leah.
</item 13>

<item 14>
Ahron Daum
Die Feiertage Israels, Die jüdischen Feiertage in er Sicht der Tradition (Herchen Verlag, Frankfurt am Main, vol. I, 1993, p. 556, vol. II, 1994, p. 557)
</item 14>

<item 15>
Paul Leo
Paul Leo was the youngest son of the Classical Philologist Friedrich Leo (1851-1914) and Cécile Leo née Hensel (1858-1928). Both parents came from families who
were assimilated German Jews, having converted to Lutheranism in the early 19th century. After the death of their father, the family lived in reduced
circumstances that were made worse by the Depression of the 1920s.
</item 15>

<item 16>
Rosely Roth
Roth was involved in many organizations and activities demanding sexual freedom and equal rights for lesbians and all members of the LGBT community during most
of her adult life. She was particularly active in bringing visibility to related issues in the local and national media when the LGBT movement was still in its
infancy in Brazil.
</item 16>

<item 17>
Pierre Goldman
Pierre Goldman was born near the end of World War II, the illegitimate son of Alter Mojze Goldman and Janine Sochaczewska, who were active in the FTP-MOI
Resistance movement. After the liberation of France, his parents separated, and his father, in concert with a group of former FTP-MOI members, kidnapped him. At
that time, Alter said that he took Pierre so that he would not grow up in the country that had seen the elimination of so many Jews. Thereafter, he had only
sporadic contact with his mother, who returned to Poland.
</item 17>

<item 18>
Manon Gropius
Alma Manon Gropius (October 5, 1916 – April 22, 1935) was the daughter of the architect Walter Gropius and the composer and diarist Alma Mahler and the
stepdaughter of the novelist and poet Franz Werfel. She is a "Randfigur" (peripheral person) whose importance lies in her key relationships to major figures: a
muse who inspired the composer Alban Berg as well as Werfel and the Nobel Prize-winning writer Elias Canetti. Manon Gropius is most often cited as the "angel"
and dedicatee of Berg's Violin Concerto (1935).
</item 18>

<item 19>
Moshe Sharett
Moshe Sharett (, born Moshe Shertok (Hebrew: )‎ 15 October 1894 – 7 July 1965) was the second Prime Minister of Israel (1954–55), serving for a little under two
years between David Ben-Gurion's two terms. He continued as Foreign Minister (1955–56) in the Mapai government.
</item 19>

<item 20>
Tzelafon
Tzelafon () is a moshav in central Israel. Located to the north of Beit Shemesh, it falls under the jurisdiction of Mateh Yehuda Regional Council. In it had a
population of .
</item 20>

<item 21>
David Rabeeya
David Rabeeya is an Iraqi Jew born in Baghdad, Iraq. He and his family later moved to Israel in about 1951. In about 1970, he moved to the United States. Over
the years, Dr. Rabeeya has taught countless students, in all schooling environments-high school, university, and elementary school. He has grown to accept all
different cultures and religions over his lifetime, as an Arab Jew. A prolific author, Dr. Rabeeya has written many books on many subjects, but they tend to
focus on the Middle East and the relationship between Jews and other groups. He currently works as a teacher for Middle and High School students.
</item 21>

<item 22>
Ashkenazi Jews
Before 2006, geneticists had largely attributed the ethnogenesis of most of the world's Jewish populations, including Ashkenazi Jews, to Israelite Jewish male
migrants from the Middle East and "the women from each local population whom they took as wives and converted to Judaism." Thus, in 2002, in line with this
model of origin, David Goldstein, now of Duke University, reported that unlike male Ashkenazi lineages, the female lineages in Ashkenazi Jewish communities "did
not seem to be Middle Eastern", and that each community had its own genetic pattern and even that "in some cases the mitochondrial DNA was closely related to
that of the host community." In his view this suggested "that Jewish men had arrived from the Middle East, taken wives from the host population and converted
them to Judaism, after which there was no further intermarriage with non-Jews."
</item 22>

<item 23>
Jews
Y DNA studies tend to imply a small number of founders in an old population whose members parted and followed different migration paths. In most Jewish
populations, these male line ancestors appear to have been mainly Middle Eastern. For example, Ashkenazi Jews share more common paternal lineages with other
Jewish and Middle Eastern groups than with non-Jewish populations in areas where Jews lived in Eastern Europe, Germany and the French Rhine Valley. This is
consistent with Jewish traditions in placing most Jewish paternal origins in the region of the Middle East. Conversely, the maternal lineages of Jewish
populations, studied by looking at mitochondrial DNA, are generally more heterogeneous. Scholars such as Harry Ostrer and Raphael Falk believe this indicates
that many Jewish males found new mates from European and other communities in the places where they migrated in the diaspora after fleeing ancient Israel. In
contrast, Behar has found evidence that about 40% of Ashkenazi Jews originate maternally from just four female founders, who were of Middle Eastern origin. The
populations of Sephardi and Mizrahi Jewish communities "showed no evidence for a narrow founder effect." Subsequent studies carried out by Feder et al.
</item 23>

<item 24>
Heinrich Gross (rabbi)
Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a
pupil in rabbinical literature of Judah Aszod.
</item 24>

<item 25>
Ashkenazi Jews
A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated "Two major groups were identified by principal component, phylogenetic, and identity by descent
(IBD) analysis: Middle Eastern Jews and European/Syrian Jews. The IBD segment sharing and the proximity of European Jews to each other and to southern European
populations suggested similar origins for European Jewry and refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to
the formation of Ashkenazi Jewry", as both groups – the Middle Eastern Jews and European/Syrian Jews – shared common ancestors in the Middle East about 2500
years ago. The study examines genetic markers spread across the entire genome and shows that the Jewish groups (Ashkenazi and non Ashkenazi) share large swaths
of DNA, indicating close relationships and that each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its
own genetic signature but is more closely related to the other Jewish groups than to their fellow non-Jewish countrymen.
</item 25>

<item 26>
Edward G. Robinson
After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States. Robinson arrived in New York City on
February 21, 1904. "At Ellis Island I was born again", he wrote. "Life for me began when I was 10 years old." He grew up on the Lower East Side, had his Bar
Mitzvah at First Roumanian-American Congregation, and attended Townsend Harris High School and then the City College of New York, planning to become a criminal
attorney. An interest in acting and performing in front of people led to him winning an American Academy of Dramatic Arts scholarship, after which he changed
his name to "Edward G. Robinson" (the G. standing for his original surname).
</item 26>

<item 27>
Adolf Rudnicki
Adolf Rudnicki, born Aron Hirschhorn (February 19, 1912, Warsaw − November 14, 1990, Warsaw) was a Polish author and essayist, best known for his works about
The Holocaust and the Jewish resistance in Poland during World War II.
</item 27>

<item 28>
Orthodox Judaism
Although sizable Orthodox Jewish communities are located throughout the United States, many American Orthodox Jews live in New York State, particularly in the
New York City Metropolitan Area. Two of the main Orthodox communities in the United States are located in New York City and Rockland County. In New York City,
the neighborhoods of Borough Park, Midwood, Williamsburg, and Crown Heights, located in the borough of Brooklyn, have particularly large Orthodox communities.
The most rapidly growing community of American Orthodox Jews is located in Rockland County and the Hudson Valley of New York, including the communities of
Monsey, Monroe, New Square, and Kiryas Joel. There are also sizable and rapidly growing Orthodox communities throughout New Jersey, particularly in Lakewood,
Teaneck, Englewood, Passaic, and Fair Lawn.
</item 28>

<item 29>
Yosyf Zisels
He was a member of the Ukrainian Helsinki group (UHG), involved in the samizdat movement, human rights activist, prominent activist in the Jewish movement in
Ukraine, and a political prisoner.
</item 29>

<item 30>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 30>

<item 31>
Gerald Rosenfeld
Gerald Rosenfeld is an American businessman, academic, and investment banker. He is well known as the former Head of Investment Banking of Lazard and as the
former CEO of Rothschild North-America from 2000 to 2007. He is currently an Adjunct Professor of Finance at New York University Stern School of Business,
teaching in their Executive Education Open Enrollment program, Integrated Law and Business Financial Risk Management. Until February 2011, Rosenfeld continued
to work at Rothschild in the capacity of senior advisor. In 2011, he returned to Lazard as a senior executive.
</item 31>

<item 32>
Ashkenazi Jews
A 2001 study by Nebel et al. showed that both Ashkenazi and Sephardic Jewish populations share the same overall paternal Near Eastern ancestries. In comparison
with data available from other relevant populations in the region, Jews were found to be more closely related to groups in the north of the Fertile Crescent.
The authors also report on Eu 19 (R1a) chromosomes, which are very frequent in Central and Eastern Europeans (54%–60%) at elevated frequency (12.7%) in
Ashkenazi Jews. They hypothesized that the differences among Ashkenazim Jews could reflect low-level gene flow from surrounding European populations and/or
genetic drift during isolation. A later 2005 study by Nebel et al., found a similar level of 11.5% of male Ashkenazim belonging to R1a1a (M17+), the dominant
Y-chromosome haplogroup in Central and Eastern Europeans.
</item 32>

<item 33>
Lina Medina
Medina has never revealed the father of the child nor the circumstances of her impregnation. Escomel suggested that she might not actually know herself, as she
"couldn't give precise responses". Lina's father was arrested on suspicion of child sexual abuse, but he was released due to lack of evidence and the biological
father was never identified. Her son grew up healthy. He died in 1979 at the age of 40.In young adulthood, Medina worked as a secretary in the Lima clinic of
Lozada, which gave her an education and helped put her son through high school. She married Raúl Jurado, who fathered her second son in 1972. As of 2002, they
lived in a poor district of Lima known as "Chicago Chico". She refused an interview with Reuters that year, just as she had turned away many reporters in years
past.
</item 33>

<item 34>
Heinrich Lossow
Heinrich Lossow's father was Arnold Hermann Lossow, a Bremen sculptor. His father moved to Munich in 1820 to study under Ernst Mayer. In Munich, Arnold Hermann
Lossow married and had three children: Carl Lossow in 1835, Friedrich Lossow in 1837, and Heinrich Lossow in 1843. The three boys had an affinity for art; Carl
became a historical painter, while Friedrich became a wildlife painter. Heinrich would outlive all of his siblings.
</item 34>

<item 35>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 35>

<item 36>
Gideon Mer
Gideon Mer (, born 1894 in Panevėžys, died 22 March 1961 in Rosh Pinna) was an Israeli scientist whose work was mostly concerned with the eradication of
malaria. He was the father of Arna Mer-Khamis and the grandfather of Juliano Mer-Khamis.
</item 36>

<item 37>
Reinhold Conrad Muschler
Reinhold Conrad Muschler aka Reno Muschler (9 August 1882 Berlin – 10 December 1957 Berlin), was a German botanist, explorer and writer, who worked on the
taxonomy of North African flora. He travelled extensively with Ernest Friedrich Gilg (1867–1933) and carried out a revision of the flora of Patagonia. His
parents were both well-known singers at the Court Opera in Berlin.
</item 37>

<item 38>
Chaya Mushka Schneersohn
Chaya Mushka Schneersohn was the daughter of Rabbi Dovber Schneuri, the second Rebbe of the Chabad Hasidic movement, and the wife of Rabbi Menachem Mendel
Schneersohn the third Rebbe.
</item 38>

<item 39>
The Prince of Egypt
Ofra Haza as Yocheved, the mother of Miriam and Aaron and birth mother of Moses. She also sang her character's number, ``Deliver Us '', in seventeen other
languages for the film's dubbing)
</item 39>

<item 40>
Alek Rapoport
Alek Rapoport (November 24, 1933, Kharkiv, Ukraine SSR – February 4, 1997, San Francisco) was a Russian Nonconformist artist, art theorist and teacher.
</item 40>

<item 41>
Ashkenazi Jews
In the generations after emigration from the west, Jewish communities in places like Poland, Russia, and Belarus enjoyed a comparatively stable socio-political
environment. A thriving publishing industry and the printing of hundreds of biblical commentaries precipitated the development of the Hasidic movement as well
as major Jewish academic centers. After two centuries of comparative tolerance in the new nations, massive westward emigration occurred in the 19th and 20th
centuries in response to pogroms in the east and the economic opportunities offered in other parts of the world. Ashkenazi Jews have made up the majority of the
American Jewish community since 1750.
</item 41>

<item 42>
Ashkenazi Jews
Atzmon's team found that the SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than
non-Jews. Results of the analysis also tally with biblical accounts of the fate of the Jews. The study also found that with respect to non-Jewish European
groups, the population most closely related to Ashkenazi Jews are modern-day Italians. The study speculated that the genetic-similarity between Ashkenazi Jews
and Italians may be due to inter-marriage and conversions in the time of the Roman Empire. It was also found that any two Ashkenazi Jewish participants in the
study shared about as much DNA as fourth or fifth cousins.
</item 42>

<item 43>
Abraham Lavender
Abraham D. Lavender (born 1940) is a professor of Sociology at Florida International University in Miami, Florida, where his special areas of interest include
ethnic relations, Judaica, political sociology, urban sociology, the sociology of sexuality, and social deviance. He is Editor in Chief of the 'Journal of
Spanish, Portuguese, and Italian Crypto Jews', and is past president of the Society for Crypto-Judaic Studies. He has previously been a professor of sociology
at St. Mary's College in Maryland, and at the University of Miami. He has taught at FIU since 1990.
</item 43>

<item 44>
Alexander Gerschenkron
Born in Odessa, then part of the Russian Empire, Gerschenkron fled the country during the Russian Civil War in 1920 to Austria, where he attended the University
of Vienna, earning a doctorate in 1928. After the Anschluss in 1938, he emigrated to the United States.
</item 44>

<item 45>
Sar-El
The association was founded in spring 1983 by Yehuda Meir Indor and Cantors. Aharon Davidi, an Israeli general, was invited to be the first director of the
organisation. Most of the volunteers arrived in Israel as part of the organization from the United States and from France. Volunteers are employed in a few
weeks the IDF workshops – usually related jobs in maintenance and Logistics. Most volunteers from the US come in groups organized by a US-based non-profit
organization Volunteers for Israel. However, Sar-El had 881 volunteers from the United States in 2015.
</item 45>

<item 46>
Emmi Pikler
Pikler's third teacher was her own husband, a mathematician and educator through whose experiences she was confirmed in its development physiological
considerations. They decided together, at the birth of her first child, to allow the child freedom of movement and to await her development patiently. At first
they lived in Trieste and later in Budapest. In 1935 Pikler qualified as a pediatrician in Hungary. Their goal was to promote the healthy development of the
child. From the experience with her daughter, she knew that a child must not be stimulated to movement and to games and that every detail in dealing with the
child and their environment is important. Pikler wrote and gave lectures about the care and upbringing of infants and young children. She published her first
book for parents in 1940 and it went through several editions in Hungary and other countries. The ten years that she worked as a family doctor were difficult
for them not only because the family was Jewish, but also because her husband was in prison for political reasons from 1936 to 1945. With the help of the
parents of the children she cared for, she and her family survived the persecution of Jews during World War II.
</item 46>

<item 47>
Ashkenazi Jews
A 2006 study found Ashkenazi Jews to be a clear, homogeneous genetic subgroup. Strikingly, regardless of the place of origin, Ashkenazi Jews can be grouped in
the same genetic cohort – that is, regardless of whether an Ashkenazi Jew's ancestors came from Poland, Russia, Hungary, Lithuania, or any other place with a
historical Jewish population, they belong to the same ethnic group. The research demonstrates the endogamy of the Jewish population in Europe and lends further
credence to the idea of Ashkenazi Jews as an ethnic group. Moreover, though intermarriage among Jews of Ashkenazi descent has become increasingly common, many
Haredi Jews, particularly members of Hasidic or Hareidi sects, continue to marry exclusively fellow Ashkenazi Jews. This trend keeps Ashkenazi genes prevalent
and also helps researchers further study the genes of Ashkenazi Jews with relative ease. It is noteworthy that these Haredi Jews often have extremely large
families.
</item 47>

<item 48>
Ashkenazi Jews
A study of haplotypes of the Y-chromosome, published in 2000, addressed the paternal origins of Ashkenazi Jews. Hammer et al. found that the Y-chromosome of
Ashkenazi and Sephardic Jews contained mutations that are also common among Middle Eastern peoples, but uncommon in the general European population. This
suggested that the male ancestors of the Ashkenazi Jews could be traced mostly to the Middle East. The proportion of male genetic admixture in Ashkenazi Jews
amounts to less than 0.5% per generation over an estimated 80 generations, with "relatively minor contribution of European Y chromosomes to the Ashkenazim," and
a total admixture estimate "very similar to Motulsky's average estimate of 12.5%." This supported the finding that "Diaspora Jews from Europe, Northwest Africa,
and the Near East resemble each other more closely than they resemble their non-Jewish neighbors." "Past research found that 50–80 percent of DNA from the
Ashkenazi Y chromosome, which is used to trace the male lineage, originated in the Near East," Richards said.
</item 48>

<item 49>
Mitzi Meyerson
She was born into a musical family in Chicago, Illinois, where she began her concert career at the age of seven. After completing her university and graduate
studies in Chicago and Oberlin, Ohio, she moved to London to co-found the ensemble Trio Sonnerie (with Monica Huggett and Sarah Cunningham), with whom she
performed and recorded extensively.
</item 49>

<item 50>
Abraham Shimonaya
Mar Abraham Shimonaya (or "Shem'onaya", circa 1862–1915) was a Bishop of the Assyrian Church of the East who converted to Catholicism in 1903 and joined the
Chaldean Catholic Church. Between 1903 and his death in 1915 he was bishop of the Chaldean diocese of Hakkari.
</item 50>
=== END ITEM id=8a5a1117a7107e02 ===

=== ITEM id=991ad9af21044262 ===
Gold sentences and facts:
Sentence 0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 0.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 0.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 0.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 0.3: The Kingdom of Saudi Arabia is north of Yemen.
  Fact 0.4: The extensive coastlines of the Kingdom of Saudi Arabia on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal.
  Fact 0.5: The Kingdom of Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 0.6: Most of the Kingdom of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 0.7: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 0.8: Because the boundaries are mostly undefined, the exact size of the Kingdom of Saudi Arabia remains unknown.
  Fact 0.9: The Saudi government estimate of the kingdom's size is 2,217,949 square kilometres.
  Fact 0.10: Other reputable estimates of the kingdom's size vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 0.11: Less than 1% of the total area of the Kingdom of Saudi Arabia is suitable for cultivation.
  Fact 0.12: In the early 1990s, population distribution in Saudi Arabia varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 1: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 1.0: Israel, officially the State of Israel, is a country in the Middle East.
  Fact 1.1: Israel is on the southeastern shore of the Mediterranean Sea.
  Fact 1.2: Israel is on the northern shore of the Red Sea.
  Fact 1.3: Israel has a land border with Lebanon to the north.
  Fact 1.4: Israel has a land border with Syria to the northeast.
  Fact 1.5: Israel has a land border with Jordan on the east.
  Fact 1.6: Israel has land borders with the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 1.7: Israel has a land border with Egypt to the southwest.
  Fact 1.8: Israel contains geographically diverse features within its relatively small area.
  Fact 1.9: Israel's economy and technology center is Tel Aviv.
  Fact 1.10: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 1.11: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 1.12: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 1.13: In 2017, 74.7% of Israel's population was Jewish, 20.8% Arab and 4.5% others.
Sentence 2: Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.  The most common desalination processes are distillation and reverse osmosis.  Desalination is currently expensive compared to most alternative sources of water, and only a very small fraction of total human use is satisfied by desalination. It is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas. However, there is growth in desalination for agricultural use, and highly populated areas such as Singapore or California. The most extensive use is in the Persian Gulf.
  Fact 2.0: Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.
  Fact 2.1: The most common desalination processes are distillation and reverse osmosis.
  Fact 2.2: Desalination is currently expensive compared to most alternative sources of water.
  Fact 2.3: Only a very small fraction of total human use is satisfied by desalination.
  Fact 2.4: Desalination is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas.
  Fact 2.5: There is growth in desalination for agricultural use.
  Fact 2.6: Highly populated areas such as Singapore or California use desalination.
  Fact 2.7: The most extensive use of desalination is in the Persian Gulf.
Sentence 3: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 3.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 3.1: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 3.2: Ibn Saud united the four regions into a single state through a series of conquests.
  Fact 3.3: Ibn Saud's conquests began in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud.
  Fact 3.4: Saudi Arabia has since been an absolute monarchy.
  Fact 3.5: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 3.6: The ultraconservative Wahhabi religious movement within Sunni Islam has been called "the predominant feature of Saudi culture".
  Fact 3.7: The global spread of the Wahhabi movement is largely financed by the oil and gas trade.
  Fact 3.8: Saudi Arabia is sometimes called "the Land of the Two Holy Mosques".
  Fact 3.9: The name refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 3.10: Al-Masjid al-Haram and Al-Masjid an-Nabawi are the two holiest places in Islam.
  Fact 3.11: As of 2013, the state of Saudi Arabia had a total population of 28.7 million.
  Fact 3.12: As of 2013, 20 million of the Saudi population were Saudi nationals and 8 million were foreigners.
  Fact 3.13: As of 2017, the population of Saudi Arabia is 33 million.
  Fact 3.14: The state's official language is Arabic.

Retrieved items:
<item 1>
National parks and nature reserves of Israel
National parks of Israel are declared historic sites or nature reserves, which are mostly operated and maintained by the National Nature and Parks Authority. As
of 2015, Israel maintains more than 400 nature reserves that protect 2,500 species of indigenous wild plants, 20 species of fish, 400 species of birds and 70
species of mammals.
</item 1>

<item 2>
Israel
Since the existence of the earliest Jewish diaspora, many Jews have aspired to return to "Zion" and the "Land of Israel", though the amount of effort that
should be spent towards such an aim was a matter of dispute. The hopes and yearnings of Jews living in exile are an important theme of the Jewish belief system.
After the Jews were expelled from Spain in 1492, some communities settled in Palestine. During the 16th century, Jewish communities struck roots in the Four
Holy Cities—Jerusalem, Tiberias, Hebron, and Safed—and in 1697, Rabbi Yehuda Hachasid led a group of 1,500 Jews to Jerusalem. In the second half of the 18th
century, Eastern European opponents of Hasidism, known as the Perushim, settled in Palestine.
</item 2>

<item 3>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 3>

<item 4>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 4>

<item 5>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 5>

<item 6>
Karakum Desert
The desert is crossed by the second largest irrigation canal in the world, the Karakum Canal, which brings water from the Amu Darya to southern regions of the
desert. Construction on the canal was started in 1954 and completed in 1958. It is 1,375 km in length, and carries 13-20 km³ of water annually. Leakages from
the canal have created lakes and ponds along the canal and the rise in groundwater has caused widespread soil salination.
</item 6>

<item 7>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 7>

<item 8>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 8>

<item 9>
Gazit
Gazit () is a kibbutz in northern Israel. Located in the Galilee, it falls under the jurisdiction of Jezreel Valley Regional Council. In it had a population of
.
</item 9>

<item 10>
Hevel Eilot Regional Council
Hevel Eilot Regional Council (, "Mo'atza Azorit Hevel Eilot") is a regional council in the Southern District of Israel, near the city of Eilat. It is the
southernmost regional council in Israel.
</item 10>

<item 11>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 11>

<item 12>
Cotton
Since cotton is somewhat salt and drought tolerant, this makes it an attractive crop for arid and semiarid regions. As water resources get tighter around the
world, economies that rely on it face difficulties and conflict, as well as potential environmental problems. For example, improper cropping and irrigation
practices have led to desertification in areas of Uzbekistan, where cotton is a major export. In the days of the Soviet Union, the Aral Sea was tapped for
agricultural irrigation, largely of cotton, and now salination is widespread.
</item 12>

<item 13>
Water supply and sanitation in South Africa
Total annual water withdrawal was estimated at 12.5 km3 in 2000, of which about 17% was for municipal water use. In the northern parts of the country, both
surface water and groundwater resources are nearly fully developed and utilised. In the well - watered southeastern regions of the country significant
undeveloped and little - used resources exist. The Gauteng area around Johannesburg, which is very water scarce, receives water from various dams in the area
such as the Vaal Dam and imports water from the Orange River system through the Lesotho Highlands Water Project, in particular from the Katse Dam. Cape Town
receives its drinking water from an extensive system of rivers and dams, including the Berg River Dam.
</item 13>

<item 14>
Israel
The following day, the armies of four Arab countries—Egypt, Syria, Transjordan and Iraq—entered what had been British Mandatory Palestine, launching the 1948
Arab–Israeli War; Contingents from Yemen, Morocco, Saudi Arabia and Sudan joined the war. The apparent purpose of the invasion was to prevent the establishment
of the Jewish state at inception, and some Arab leaders talked about driving the Jews into the sea. According to Benny Morris, Jews felt that the invading Arab
armies aimed to slaughter the Jews. The Arab league stated that the invasion was to restore law and order and to prevent further bloodshed.
</item 14>

<item 15>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 15>

<item 16>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 16>

<item 17>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 17>

<item 18>
Israel
Israel is served by two international airports, Ben Gurion International Airport, the country's main hub for international air travel near Tel Aviv-Yafo, Ovda
Airport in the south, as well as several small domestic airports. Ben Gurion, Israel's largest airport, handled over 12.1 million passengers in 2010. On the
Mediterranean coast, Haifa Port is the country's oldest and largest port, while Ashdod Port is one of the few deep water ports in the world built on the open
sea. In addition to these, the smaller Port of Eilat is situated on the Red Sea, and is used mainly for trading with Far East countries.
</item 18>

<item 19>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 19>

<item 20>
Water resources
Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.  The most common desalination processes are
distillation and reverse osmosis.  Desalination is currently expensive compared to most alternative sources of water, and only a very small fraction of total
human use is satisfied by desalination. It is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas.
However, there is growth in desalination for agricultural use, and highly populated areas such as Singapore or California. The most extensive use is in the
Persian Gulf.
</item 20>
=== END ITEM id=991ad9af21044262 ===

=== ITEM id=51acad9b7354bb9e ===
Gold sentences and facts:
Sentence 0: Friday Ossai Osanebi (born August 7, 1980) is a Nigerian and a member of the Delta State House of Assembly the Lawmaker representing Ndokwa East Local Government Constituency in the State House of Assembly.
  Fact 0.0: Friday Ossai Osanebi was born on August 7, 1980.
  Fact 0.1: Friday Ossai Osanebi is Nigerian.
  Fact 0.2: Friday Ossai Osanebi is a member of the Delta State House of Assembly.
  Fact 0.3: Friday Ossai Osanebi is the lawmaker representing Ndokwa East Local Government Constituency in the State House of Assembly.
Sentence 1: Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
  Fact 1.0: Rosaline Patricia Irorefe Bozimo was born on 1 January 1946.
  Fact 1.1: Rosaline Patricia Irorefe Bozimo is a Nigerian lawyer.
  Fact 1.2: Rosaline Patricia Irorefe Bozimo was appointed Chief Justice of Delta State with effect from 23 March 2003.
  Fact 1.3: Rosaline Patricia Irorefe Bozimo retired on 1 January 2011.
  Fact 1.4: Rosaline Patricia Irorefe Bozimo was succeeded by Honorable Justice Abiodun Smith.

Retrieved items:
<item 1>
Sulaiman Mohammed Nazif
Sulaiman Mohammed Nazif (born 14 April 1970) was elected Senator for the Bauchi North constituency of Bauchi State, Nigeria, taking office on 29 May 2007. He
was elected on the Action Congress (AC) platform.
</item 1>

<item 2>
Chief Justice of the United States
The Chief Justice of the United States is the chief judge of the Supreme Court of the United States. As such, he is head of the United States federal court
system, which functions as the judicial branch of the nation's federal government. The Chief Justice is one of nine Supreme Court justices; the other eight have
the title Associate Justice.
</item 2>

<item 3>
Rosaline Bozimo
Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She
retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
</item 3>

<item 4>
Friday Osanebi
Friday Ossai Osanebi (born August 7, 1980) is a Nigerian and a member of the Delta State House of Assembly the Lawmaker representing Ndokwa East Local
Government Constituency in the State House of Assembly.
</item 4>

<item 5>
Chief Judge of Rivers State
As of 2016, Adama Lamikanra is currently the acting Chief Judge of Rivers State. She is preceded by Daisy W. Okocha, the first woman to ever serve in that
office.
</item 5>

<item 6>
Festus Olabode Ola
Festus Olabode Ola (born 12 November 1956) was elected Senator for Ekiti Central constituency of Ekiti State, Nigeria, taking office on 30 June 2009. He is a
member of the Action Congress (AC) party.
</item 6>

<item 7>
Bart Magunda Katureebe
Bart Magunda Katureebe is a Ugandan judge and the Chief Justice of Uganda. He was appointed to that position on 5 March 2015. Before that, he was a justice of
the Supreme Court of Uganda.
</item 7>

<item 8>
R. Banumathi
R. Banumathi (born 20 July 1955) is a judge of the Supreme Court of India. She is from Tamil Nadu and the sixth woman to be a Judge of the Indian Supreme Court.
Earlier, she had served as the Chief Justice of Jharkhand High Court and judge at Madras High Court.
</item 8>

<item 9>
Orezi
Esegine Allen (born 28 March 1986), better known by his stage name Orezi, is a Nigerian musician from Delta State. He rose to prominence with his song "Rihanna"
in 2013.
</item 9>

<item 10>
Joseph Abiodun Adetiloye
Joseph Abiodun Adetiloye (Odo-Owa, Ekiti State, 25 December 1929 - Odo-Owa, Ekiti State, 14 December 2012) was the former Primate of the Church of Nigeria. He
was married briefly for 11 months, until his wife's death in 1968; they had a son.
</item 10>
=== END ITEM id=51acad9b7354bb9e ===
