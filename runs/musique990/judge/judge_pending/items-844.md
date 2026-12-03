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

=== ITEM id=6f931bc63fdf111f ===
Gold sentences and facts:
Sentence 0: Estrin has received numerous academic and popular recognitions for her research. She was named one of "Popular Science"'s "Brilliant 10" in 2003. In 2007, she was elected a Fellow of the American Academy of Arts and Sciences, and in 2009 was inducted into the National Academy of Engineering. She is a fellow of the ACM and the IEEE.
  Fact 0.0: Estrin has received numerous academic and popular recognitions for her research.
  Fact 0.1: Estrin was named one of "Popular Science"'s "Brilliant 10" in 2003.
  Fact 0.2: Estrin was elected a Fellow of the American Academy of Arts and Sciences in 2007.
  Fact 0.3: Estrin was inducted into the National Academy of Engineering in 2009.
  Fact 0.4: Estrin is a fellow of the ACM.
  Fact 0.5: Estrin is a fellow of the IEEE.
Sentence 1: Communications of the ACM is the monthly journal of the Association for Computing Machinery (ACM). It was established in 1958, with Saul Rosen as its first managing editor. It is sent to all ACM members.
  Fact 1.0: Communications of the ACM is the monthly journal of the Association for Computing Machinery (ACM).
  Fact 1.1: Communications of the ACM was established in 1958.
  Fact 1.2: Saul Rosen was the first managing editor of Communications of the ACM.
  Fact 1.3: Communications of the ACM is sent to all ACM members.

Retrieved items:
<item 1>
Lucy Diggs Slowe
In 1922, Slowe was appointed the first Dean of Women at Howard University. She continued in that role at Howard for 15 years until her death. In addition, Slowe
created and led two professional associations to support college administrators.
</item 1>

<item 2>
Jean Grossholtz
Thelma Jean Grossholtz (born April 17, 1929) "Professor Emeritus of Politics and Women's Studies" at Mount Holyoke College in South Hadley, Massachusetts. Jean
is a feminist-activist whose dedication and expertise on social justice issues—poverty, water, food, and the effects of globalization, to name a few—have made
her a legend on the Mount Holyoke campus, in the Pioneer Valley of Massachusetts where she resides, and beyond.
</item 2>

<item 3>
Dwight B. Heath
Dwight B. Heath (born November 19, 1930) is Research Professor of Anthropology at Brown University in Providence, Rhode Island. He has published extensively in
many areas of anthropology, especially on the subject of alcohol drinking patterns and their relationship to culture. Heath earned his Ph.D. from Yale in 1959,
as well as his undergraduate degree from Harvard. Heath has critiqued the viability of neo-prohibitionism as an effective approach to reducing alcohol abuse and
consults on a diversity of issues with governments and scientific organizations around the world.
</item 3>

<item 4>
Communications of the ACM
Communications of the ACM is the monthly journal of the Association for Computing Machinery (ACM). It was established in 1958, with Saul Rosen as its first
managing editor. It is sent to all ACM members.
</item 4>

<item 5>
William A. Gahl
William A. Gahl is the current Clinical Director of the National Human Genome Research Institute at the NIH main campus in Bethesda, MD.
</item 5>

<item 6>
Carlinville Chapter House
The Carlinville Chapter House is a historic building located at 111 S. Charles St. in Carlinville, Illinois. The building was constructed between 1909 and 1910
as a meetinghouse for Carlinville's chapter of the American Woman's League. The American Woman's League was a political and social organization founded by
magazine publisher Edward Gardner Lewis in 1908. The organization was created to promote feminist causes, particularly the women's suffrage movement; Lewis also
intended for the organization to promote and sell his women's magazines. Lewis commissioned the St. Louis architectural firm of Helfensteller, Hirsch & Watson
to design five classes of buildings which the League would use as meetinghouses. The Carlinville Chapter House is an example of a Class I building, which was
designed for clubs with 30 to 60 members. The building was designed in the Prairie School style and cost $1,200. After the club disbanded, the building was
converted to a private home.
</item 6>

<item 7>
Camille Fronk Olson
Camille Fronk Olson is the Chair of Brigham Young University's (BYU) Department of Ancient Scripture in its college of religion, and a scholar who has written
multiple books on the role of women in the scriptures. She has also spoken widely in various forums on LDS beliefs especially as they relate to women.
</item 7>

<item 8>
Deaf education
John Bulwer, an English physician, wrote five works on bodily human communication (particularly gestures). He was the first person in England to propose
educating deaf people, outlining plans for an academy in Philocophus and The Dumbe mans academie.
</item 8>

<item 9>
Jill Bauman
Jill Bauman got her Bachelor of Arts from Adelphi University. She did her Graduate work at Adelphi University and Queens College. She is a Life Member of the
Art Students League of New York.
</item 9>

<item 10>
Pam Belluck
Pam Belluck, an American journalist and author, is a health and science writer for "The New York Times" and author of the acclaimed nonfiction book "Island
Practice," which is in development for a television series.
</item 10>

<item 11>
Jane Leslie Conly
Jane Leslie Conly (born 1948) is an American author, the daughter of author Robert C. O'Brien. She started her literary work by finishing the manuscript for her
father's "Z for Zachariah" in 1974 after his death.
</item 11>

<item 12>
Myron Orfield
Myron Orfield (born July 27, 1961) is an American law professor at the University of Minnesota, director of its Institute on Metropolitan Opportunity, and a
former non-resident senior fellow at the Brookings Institution. He has been called "the most influential social demographer in America's burgeoning regional
movement." Orfield teaches and writes in the fields of civil rights, state and local government, state and local finance, land use, questions of regional
governance, and the legislative process. He is known for developing a classification scheme for U.S. suburbs (based on stage of development, social stress and
fiscal capacity), documenting suburban racial change and resegregation, and for developing innovative regional land use, public finance, and governmental
reforms. He is a former member of the Minnesota Legislature, having served in both the state house (1991-2001) and senate (2001-2003) and is the younger brother
of Gary Orfield, a political scientist at UCLA.
</item 12>

<item 13>
Hilda Crosby Standish
Hilda Crosby Standish (1902 – June 1, 2005) was a pioneer in the birth control movement in the state of Connecticut. In 1935, she became medical director of the
Maternal Health Center in Hartford, the state's first birth control clinic. Dr. Standish was inducted into the Connecticut Women's Hall of Fame in 1994.
</item 13>

<item 14>
European Journal of Human Genetics
The European Journal of Human Genetics is a monthly peer-reviewed scientific journal published by the Nature Publishing Group on behalf of the European Society
of Human Genetics. It covers all aspects of human genetics.
</item 14>

<item 15>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 15>

<item 16>
Cynthia Ona Innis
Cynthia Ona Innis (born 1969) is an American painter, sculptor and visual artist raised in San Diego and based out of Oakland. Her work has been described as
"paintings one doesn't look at so much as immerse oneself in", as well as "sensual", "organic" and "science fiction-y" where "a futuristic heaven-meets-hell".
Innis graduated with a B.A. from the University of California at Berkeley and earned her post-graduate M.F.A. from Rutgers University in New Brunswick, New
Jersey. She has received the San Francisco Arts Commission Honorarium, the James D. Phelan Award in printmaking, a MacDowell Colony Fellowship and Residency
award, and the James D. Phelan Award in painting, among other awards and recognition.
</item 16>

<item 17>
Silent Sentinels
The Silent Sentinels were a group of women in favor of women's suffrage organized by Alice Paul and the National Woman's Party. They protested in front of the
White House during Woodrow Wilson's presidency starting on January 10, 1917. The Silent Sentinels started to protest after a meeting with the president on
January 9, 1917, during which he told the women to ``concert public opinion on behalf of women's suffrage. ''The women protested for six days a week until June
4, 1919 when the Nineteenth Amendment to the United States Constitution was passed both by the House of Representatives and the Senate.
</item 17>

<item 18>
Bob Cesca
Bob Cesca (born July 12, 1971) is an American director, producer, writer, actor, blogger and political commentator. He is the Managing Editor of "The Daily
Banter", a news and opinion site founded by Ben Cohen, where he also writes a daily political column. He's also a regular contributor for "Salon.com".
</item 18>

<item 19>
Frieda Robscheit-Robbins
Frieda S. Robscheit-Robbins (8 June 1888 – 18 December 1973) was a German-born American pathologist who worked closely with George Hoyt Whipple, conducting
research into the use of liver tissue in treatment of pernicious anaemia, co-authoring 21 papers between 1925 and 1930. Whipple received a Nobel Prize in 1934
in recognition of this work, but Robscheit-Robbins was not recognized in this award, although Whipple did share the prize money with her. Had she won the Nobel
Prize alongside Whipple, Robscheit-Robbins would have been the second woman after Marie Curie to win the prestigious international award, and the first American
woman to do so.
</item 19>

<item 20>
Florence Meyer
She was born in New York City, the eldest daughter of Eugene Meyer (1875–1959), future publisher of the Washington Post, and Agnes Elizabeth (Ernst) Meyer
(1887–1970). Her younger sister was the future Washington Post publisher Katharine Graham. Her father was Jewish and her mother was Lutheran, from a family of
German descent. Along with her four siblings, she was baptized as a Lutheran but attended an Episcopal church.
</item 20>

<item 21>
A Jury of Her Peers
"A Jury of Her Peers", written in 1917, is a short story by Susan Glaspell, loosely based on the 1900 murder of John Hossack (not the famed abolitionist), which
Glaspell covered while working as a journalist for the Des Moines Daily News. It is seen as an example of early feminist literature because two female
characters are able to solve a mystery that the male characters cannot. They are aided by their knowledge of women's psychology.
</item 21>

<item 22>
Reed Wickner
Reed Wickner graduated from Cornell University with a B.A. degree in 1962. He then went to medical school at Georgetown University and received his M.D. degree
in 1966. He is a member of the National Academy of Sciences (NAS), the American Academy of Arts and Sciences [(AAAS)], and the American Academy of Microbiology,
and has been a fellow of the American Association for the Advancement of Science. He is (as of 2012) Chief of the Laboratory of Biochemistry and Genetics at the
National Institute of Diabetes & Digestive & Kidney Diseases, part of the National Institutes of Health. His research interests pertain to prions and amyloid
diseases.
</item 22>

<item 23>
Psychology of Addictive Behaviors
Psychology of Addictive Behaviors is a peer-reviewed academic journal of the American Psychological Association that publishes original articles related to the
psychological aspects of addictive behaviors 8 times a year. The current editor-in-chief is Nancy M. Petry (University of Connecticut School of Medicine).
</item 23>

<item 24>
Access for Afghan Women Act
The Access for Afghan Women Act of 2003 is a bill introduced in the United States House of Representatives by Representatives Carolyn Maloney (Democrat, New
York) and Dana Rohrabacher (Republican, California). The bill was submitted on March 27, 2003 to the House of Representatives and was immediately referred to
the House Committee on International Relations.
</item 24>

<item 25>
Birth control in the United States
Birth control advocacy organizations around the world also began to collaborate. In 1946, Sanger helped found the International Committee on Planned Parenthood,
which evolved into the International Planned Parenthood Federation and soon became the world's largest non-governmental international family planning
organization. In 1952, John D. Rockefeller III founded the influential Population Council. Fear of global overpopulation became a major issue in the 1960s,
generating concerns about pollution, food shortages, and quality of life, leading to well - funded birth control campaigns around the world. The 1994
International Conference on Population and Development and the 1995 Fourth World Conference on Women addressed birth control and influenced human rights
declarations which asserted women's rights to control their own bodies.
</item 25>

<item 26>
Yale Law & Policy Review
The Yale Law & Policy Review is a biannual student-run law review at the Yale Law School covering the intersection of law and policy. The 2007 "ExpressO" Guide
to Top Law Reviews ranked the journal first among law and society law reviews based on the number of manuscripts received.
</item 26>

<item 27>
Frances E. Allen
Frances Elizabeth "Fran" Allen (born August 4, 1932) is an American computer scientist and pioneer in the field of optimizing compilers. Allen was the first
female IBM Fellow and in 2006 became the first woman to win the Turing Award. Her achievements include seminal work in compilers, program optimization, and
parallelization. Since 2002, she has been a Fellow Emerita from IBM.
</item 27>

<item 28>
The Democratic Paradox
The Democratic Paradox is a collection of essays by the Belgian political theorist Chantal Mouffe, published in 2000 by Verso Books. The essays offer further
discussion of the concept of radical democracy that Mouffe explored in "Hegemony and Socialist Strategy", co-authored by Ernesto Laclau. In this collection,
Mouffe deals with the specific conflicts between the post-Marxist democratic theory that she and Laclau theorized in "Hegemony and Socialist Strategy" and the
competing democratic theories proposed by Jürgen Habermas and John Rawls. Verso's UK blog characterizes "The Democratic Paradox" as Mouffe's most accessible
review of her perspectives on radical democracy.
</item 28>

<item 29>
The Journal of Men's Studies
The Journal of Men's Studies (abbreviated JMS) is a peer-reviewed journal established in 1992 as the first published by Men's Studies Press. As of 2015 the
journal is published by Sage Publications.
</item 29>

<item 30>
Roberto Andorno
Roberto Andorno is Associate Professor at the Faculty of Law, University of Zurich (Switzerland). He is also Research Fellow at the University's Institute of
Biomedical Ethics and Medical History. Originally from Argentina, he holds doctoral degrees in law from the Universities of Buenos Aires (1991) and Paris XII
(1994), both on topics related to the ethical and legal aspects of assisted reproductive technologies. Between 1999 and 2005 he conducted various research
projects relating to global bioethics, human dignity, and human rights at the Laval University (Quebec, Canada), and at the Universities of Göttingen and
Tübingen, in Germany.
</item 30>

<item 31>
Sharon Negele
Sharon Negele is a member of the Indiana House of Representatives. She holds a bachelor's degree from Western Michigan University and a master's degree from the
University of Houston.
</item 31>

<item 32>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 32>

<item 33>
E. E. Aiken
Born in Newington, Connecticut, he graduated from Yale University in 1881, where he was Phi Beta Kappa and a member of Skull and Bones. The following year he
published "The Secret Society System." While not naming Skull and Bones, he objected to the exclusiveness of societies and fraternities. He wrote: "Real
friendship is not the result of formal compacts and societies; the spiritual bond is the true one, covenants of friendship are unnecessary, compacts are made
for different ends."
</item 33>

<item 34>
University of Pennsylvania v. Equal Employment Opportunity Commission
University of Pennsylvania v. Equal Employment Opportunity Commission, 493 U.S. 182 (1990), is a US labor law case of the US Supreme Court holding neither
common law evidentiary privilege, nor First Amendment academic freedom protects peer review materials that are relevant to charges of racial or sexual
discrimination in tenure decisions.
</item 34>

<item 35>
Archives of Scientific Psychology
Archives of Scientific Psychology is an open access academic journal published by the American Psychological Association. The journal publishes articles
pertaining to the many different sub-fields of psychology, including neuroscience and political psychology. The journal includes articles that cover the many
different research methodologies employed by psychologists. The editor-in-chief is Cecil R. Reynolds (Texas A&M University). It is abstracted and indexed in
PsycINFO.
</item 35>

<item 36>
Martin J. Silverstein
Silverstein was born in New York City in 1954 and grew up in Elizabeth, New Jersey and Lower Merion Township, Pennsylvania. He received a B.A. in Political
Science from Rutgers University-New Brunswick in 1976, a J.D. from Temple University Beasley School of Law (senior member of Law Review) in 1979, and an LL.M.
from the University of Pennsylvania Law School in 2008 .
</item 36>

<item 37>
Elaine H. Kim
Elaine H. Kim is a writer, editor and professor in Asian American Studies at the University of California, Berkeley. Some of her books are "Dangerous Women:
Gender and Korean Nationalism" (co-editor with Chungmoo Choi); "Making More Waves: New Writing by Asian American Women" (co-editor with Lilia V. Villanueva and
Asian Women United of California); and "East to America: Korean-American Life Stories" (co-editor with Eui-Young Yu). Kim has also produced several videos about
Asian American women.
</item 37>

<item 38>
Zena Tsarfin
Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College. While attending college, she entered the publishing industry
at 19 as an intern for the magazine "High Times". She later returned to "High Times", serving as the magazine's managing editor until 2001 and then again from
March 2006 to January 2007. From 2014–2016, Tsarfin was"High Times"' director of digital media.
</item 38>

<item 39>
The Feminine Mystique
The Feminine Mystique is a book written by Betty Friedan which is widely credited with sparking the beginning of second - wave feminism in the United States. It
was published on February 19, 1963 by W.W. Norton.
</item 39>

<item 40>
Van Riebeeck Society
The Van Riebeeck Society is a South African organisation founded in 1918, setting itself the goal of republishing historical primary sources and making these
available to the average reader. With rare exceptions a new volume has been published annually. Fees from subscribing members finance the publications. The
Society's publications maintain a high academic standard and it has produced valuable Africana.
</item 40>

<item 41>
Rosely Roth
Roth was involved in many organizations and activities demanding sexual freedom and equal rights for lesbians and all members of the LGBT community during most
of her adult life. She was particularly active in bringing visibility to related issues in the local and national media when the LGBT movement was still in its
infancy in Brazil.
</item 41>

<item 42>
Connie Clausen
Connie Clausen (born Constance Clausen on June 11, 1923, in Menasha, Wisconsin, and died September 7, 1997, in New York City) was an actress, author, and
literary agent.
</item 42>

<item 43>
Harriet Arbuthnot
Born into the periphery of the British aristocracy and married to a politician and member of the establishment, she was perfectly placed to meet all the key
figures of the Regency and late Napoleonic eras. Recording meetings and conversations often verbatim, she has today become the "Mrs. Arbuthnot" quoted in many
biographies and histories of the era. Her observations and memories of life within the British establishment are not confined to individuals but document
politics, great events and daily life with an equal attention to detail, providing historians with a clear picture of the events described. Her diaries were
themselves finally published in 1950 as The Journal of Mrs Arbuthnot.
</item 43>

<item 44>
Maria Goranova
Maria Goranova (Bulgarian: Мария Горанова) is an associate professor of management at the University of Wisconsin Milwaukee. She conducts research on
shareholder empowerment and activism, corporate governance, and corporate strategy. She serves on the editorial board of Journal of Management, and is a member
of the Academy of Management, International Association for Business and Society, and Strategic Management Society. Her research has been published in a number
of leading journals including Strategic Management Journal, Organization Science, Academy of Management Perspectives, Journal of Business Research, and Academy
of Management Proceedings. She is also recipient of Distinguished Paper and Best Reviewer Awards from the Academy of Management.
</item 44>

<item 45>
Anthropology
Cyborg anthropology originated as a sub-focus group within the American Anthropological Association's annual meeting in 1993. The sub-group was very closely
related to STS and the Society for the Social Studies of Science. Donna Haraway's 1985 Cyborg Manifesto could be considered the founding document of cyborg
anthropology by first exploring the philosophical and sociological ramifications of the term. Cyborg anthropology studies humankind and its relations with the
technological systems it has built, specifically modern technological systems that have reflexively shaped notions of what it means to be human beings.
</item 45>

<item 46>
Megan McCafferty
Megan Fitzmorris McCafferty (born 1973) is an American author known for "The New York Times" bestselling Jessica Darling series of young adult novels published
between 2001 and 2009. McCafferty gained international attention in 2006 when novelist Kaavya Viswanathan was accused of plagiarizing the first two Jessica
Darling novels.
</item 46>

<item 47>
James T. Schleifer
James Thomas Schleifer is an American historian, and emeritus Dean of the Mother Irene Gill Memorial Library, and professor at the College of New Rochelle.
</item 47>

<item 48>
Sar-El
The association was founded in spring 1983 by Yehuda Meir Indor and Cantors. Aharon Davidi, an Israeli general, was invited to be the first director of the
organisation. Most of the volunteers arrived in Israel as part of the organization from the United States and from France. Volunteers are employed in a few
weeks the IDF workshops – usually related jobs in maintenance and Logistics. Most volunteers from the US come in groups organized by a US-based non-profit
organization Volunteers for Israel. However, Sar-El had 881 volunteers from the United States in 2015.
</item 48>

<item 49>
Andrew Szanton
A 1985 graduate of Princeton University, Andrew Szanton worked for several years as an oral historian for the Smithsonian Institution before becoming an author.
It was through the Smithsonian that Szanton first encountered the Hungarian-American Eugene Wigner, a famously modest man who had always resisted entreaties to
write his memoirs. Reminded of his own mortality by the raft of old friends and colleagues dying, Dr. Wigner agreed to write his memoir, with Szanton assisting.
The result was "The Recollections of Eugene P. Wigner".
</item 49>

<item 50>
Russell T. McCutcheon
Russell Tracey McCutcheon (born 1961) is a Canadian religion scholar with a PhD in religious studies from the University of Toronto in 1995. He is a professor
and was department chair from 2001 to 2009 at the University of Alabama. He was one of the editors of the quarterly periodical "Method & Theory in the Study of
Religion", 1997–2001. In 2005, McCutcheon was elected President of the Council of Societies for the Study of Religion, headquartered at Rice University. He is
the founder and series editor for the anthology series, Critical Categories in the Study of Religion.
</item 50>

<item 51>
Deborah Estrin
Estrin has received numerous academic and popular recognitions for her research. She was named one of "Popular Science"'s "Brilliant 10" in 2003. In 2007, she
was elected a Fellow of the American Academy of Arts and Sciences, and in 2009 was inducted into the National Academy of Engineering. She is a fellow of the ACM
and the IEEE.
</item 51>

<item 52>
Death Studies
Death Studies is a peer-reviewed academic journal published ten times a year by Routledge and sponsored by the Association for Death Education and Counseling -
The Thanatology Association. It focuses on issues related to death, dying, bereavement, and death education.
</item 52>

<item 53>
Journal of Theoretical Biology
The journal was established in 1961. Its founding editor-in-chief was English biologist James F. Danielli, who remained editor until his death in 1984. Other
notable founding members of the Editorial Board included Melvin Calvin, Barry Commoner, Christian De Duve, Daniel Mazia, Jacques Monod, Conrad Waddington, and
John Zachary Young. The "Journal of Theoretical Biology" is published by Elsevier and, , the editors-in-chief are Denise Kirschner (University of Michigan
Medical School), Yoh Iwasa (Kyushu University), and Lewis Wolpert (University College London). According to the "Journal Citation Reports", the journal has a
2015 impact factor of 2.049.
</item 53>

<item 54>
The New England Quarterly
The New England Quarterly is a peer-reviewed academic journal consisting of articles on New England's cultural, literary, political, and social history. The
journal contains essays, interpretations of traditional texts, essay reviews and book reviews. "The New England Quarterly" was established in 1928 and is
published by MIT Press for The New England Quarterly Inc., a nonprofit sponsored by the University of Massachusetts Boston and the Colonial Society of
Massachusetts, and supported by the Massachusetts Cultural Council. MIT Press began publishing the journal in 2007.
</item 54>

<item 55>
Friedrich Ebert Foundation
The Friedrich Ebert Foundation ("German: Friedrich-Ebert-Stiftung; Abbreviation: FES") is a German political foundation associated with the Social Democratic
Party of Germany (SPD), yet independent of it. Established in 1925 as the political legacy of Friedrich Ebert, Germany's first democratically elected President,
it is the largest and oldest of the German party-associated foundations. It is headquartered in Bonn and Berlin, and has offices and projects in over 100
countries. It is Germany's oldest organisation to promote democracy, political education, and promote students of outstanding intellectual abilities and
personality.
</item 55>

<item 56>
ACM SIGGRAPH
ACM SIGGRAPH convenes the annual SIGGRAPH conference, attended by tens of thousands of computer professionals. The organization also sponsors other conferences
around the world, and regular events are held by its professional and student chapters in several countries.
</item 56>

<item 57>
DeltaWomen
Delta Women is a non-governmental organization founded primarily to enable the women of Delta State, Nigeria. The organization advocates for women rights,
creates awareness and holds seminars on child abuse and campaigns on female sexual harassment in higher educational institutions.
</item 57>

<item 58>
Psychiatric Rehabilitation Journal
Psychiatric Rehabilitation Journal is a peer-reviewed medical journal published by the American Psychological Association. It was established in 1978 and covers
research on the topics of "rehabilitation, psychosocial treatment, and recovery of people with serious mental illnesses". The current editor-in-chief is Sandra
G. Resnick (Yale University).
</item 58>

<item 59>
Doris Pack
Doris Pack (born 18 March 1942, Schiffweiler) is a German politician, President of EPP Women ,President of the Robert Schuman Institute and former Member of the
European Parliament 1989-2014. She served as a member of the Bundestag 1974–1983 and 1985–1989. She is a member of the conservative Christian Democratic Union,
part of the European People's Party. Pack is the chair of the EU Committee on Culture and Education (since 2009).
</item 59>

<item 60>
Erik Neutsch
After 1960 Neutsch worked both as a journalist and as a writer of books.   In 1963 he became a member of the SED regional leadership team and in 1970/71 he
spent a year as a volunteer Political commissar with the National People's Army.
</item 60>

<item 61>
Abraham Lavender
Abraham D. Lavender (born 1940) is a professor of Sociology at Florida International University in Miami, Florida, where his special areas of interest include
ethnic relations, Judaica, political sociology, urban sociology, the sociology of sexuality, and social deviance. He is Editor in Chief of the 'Journal of
Spanish, Portuguese, and Italian Crypto Jews', and is past president of the Society for Crypto-Judaic Studies. He has previously been a professor of sociology
at St. Mary's College in Maryland, and at the University of Miami. He has taught at FIU since 1990.
</item 61>

<item 62>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 62>

<item 63>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 63>

<item 64>
United States Society for Education through Art
The United States Society for Education through Art (USSEA) is an American national association whose members work in curriculum development, teaching and
research related to art education and cultural differences, and who share interests in art educational content and strategies which promote tolerance and
appreciation of the arts of non-mainstream cultural peoples. The mission of the society is to promote greater understanding and respect for learners from all
ethnic, minority, and socio-cultural backgrounds through research, art curricula, instruction, and practices that are inclusive and culturally sensitive.
</item 64>

<item 65>
Age of Enlightenment
The first significant work that expressed scientific theory and knowledge expressly for the laity, in the vernacular, and with the entertainment of readers in
mind, was Bernard de Fontenelle's Conversations on the Plurality of Worlds (1686). The book was produced specifically for women with an interest in scientific
writing and inspired a variety of similar works. These popular works were written in a discursive style, which was laid out much more clearly for the reader
than the complicated articles, treatises, and books published by the academies and scientists. Charles Leadbetter's Astronomy (1727) was advertised as "a Work
entirely New" that would include "short and easie  [sic] Rules and Astronomical Tables." The first French introduction to Newtonianism and the Principia was
Eléments de la philosophie de Newton, published by Voltaire in 1738. Émilie du Châtelet's translation of the Principia, published after her death in 1756, also
helped to spread Newton's theories beyond scientific academies and the university.
</item 65>

<item 66>
Ben Shuldiner
Shuldiner (b. April 19, 1977) was raised in New York, though his family moved considerably when he was a child due to his father Joseph Shuldiner's involvement
in the movement to improve public housing (Joseph Shuldiner eventually became an undersecretary of housing in the Clinton Administration). When Ben Shuldiner
attended Harvard University as an undergraduate, he became involved in labor activism and was selected to join the inaugural class of the AFL-CIO’s Union
Summer, where he worked organizing day care workers in urban Chicago. On campus, he co-founded Harvard’s Progressive Student Labor Movement to fight for living
wages for university employees and also served as a sports writer for The Harvard Crimson. In addition to his primary study of History of Science, he took
graduate-level education courses to earn his teaching credentials and graduated Magna Cum Laude in 1999.
</item 66>

<item 67>
The Homo Handbook
The Homo Handbook: Getting in Touch with Your Inner Homo: A Survival Guide for Lesbians and Gay Men was published in 1996 by Simon & Schuster's Fireside Books
imprint. Written by comedian Judy Carter, the self-help book for the LGBTQ community won the Lambda Literary Award for Best Humor Book at the 9th Lambda
Literary Awards. The book is a comedic guidebook that addresses issues such as coming out, dating, and dealing with discrimination.
</item 67>

<item 68>
Joan Shorenstein
In 1985 Joan Shorenstein died of breast cancer and the following year, her parents donated $5 million to Harvard University to establish what is now known as
the Shorenstein Center on Media, Politics and Public Policy. It is currently run by the former Senior Vice President and Deputy Publisher of the "Los Angeles
Times," Nicco Mele.
</item 68>

<item 69>
Jessie Woodrow Wilson Sayre
Jessie Woodrow Wilson Sayre (August 28, 1887 – January 15, 1933) was a daughter of US President Woodrow Wilson and Ellen Louise Axson. She was a political
activist, and "She worked vigorously for women's suffrage, social issues, and to promote her father's call for a League of Nations, and emerged as a force in
the Massachusetts Democratic Party."
</item 69>

<item 70>
Diana E. H. Russell
Diana E. H. Russell (born 6 November 1938) is a feminist writer and activist. Born and raised in Cape Town, South Africa, she moved to England in 1957, and then
to the United States in 1961. For the past 45 years she has been engaged in research on sexual violence against women and girls. She has written numerous books
and articles on rape, including marital rape, femicide, incest, misogynist murders of women, and pornography. For "The Secret Trauma", she was co-recipient of
the 1986 C. Wright Mills Award. She was also the recipient of the 2001 Humanist Heroine Award from the American Humanist Association. She was also an organizer
of the First International Tribunal on Crimes against Women, in Brussels in March 1976.
</item 70>

<item 71>
Linda Greenhouse
Linda Joyce Greenhouse (born January 9, 1947) is the Knight Distinguished Journalist in Residence and Joseph M. Goldstein Lecturer in Law at Yale Law School.
She is a Pulitzer Prize-winning reporter who covered the United States Supreme Court for nearly three decades for "The New York Times". She is President of the
American Philosophical Society (since 2017), and a member of the Phi Beta Kappa Senate.
</item 71>

<item 72>
Gerald Koocher
Gerald Koocher earned an undergraduate degree in psychology from Boston University in 1968. He completed a master's degree (1970) and Ph.D. (1972) in clinical
psychology from the University of Missouri. He worked full-time at Boston's Children's Hospital from 1971 to 2001, ultimately serving as chief of psychology.
While at Boston Children's, he was an associate professor at Harvard Medical School. In June 2001 he became a professor and dean of the School of Nursing and
Health Sciences at Simmons College in Boston. He later served as associate provost at Simmons, while continuing part-time service at Boston Children's Hospital
and Harvard Medical School. He began serving as dean of the College of Science and Health at DePaul University on July 1, 2013. In September, 2018 he began
serving as Provost and Senior Vice President for Academic Affairs at Quincy College.
https://www.patriotledger.com/news/20180717/quincy-college-hires-first-ever-provost
</item 72>

<item 73>
Clara database
The Clara database is a database named after Clara Peeters that is operated by the National Museum of Women in the Arts. It contains biographical information on
18,000 women visual artists of all time periods and nationalities. The information was drawn primarily from materials in NMWA's own archives, but various
portraits used to document the entries were obtained from other libraries in the NMWA's network. The database was updated between 2008 and 2012 and the museum
has plans to incorporate it into their main website.
</item 73>

<item 74>
Lijia Zhang
Lijia Zhang or Zhang Lijia (born in May 1, 1964 in Nanjing) is a writer, journalist and public speaker. She describes herself as a communicator between China
and the world and has given talks at conferences about contemporary China and lectured at many top universities including Stanford and Harvard and the
University of Sydney.
</item 74>

<item 75>
Humanism
This early group was democratically organised, with male and female members participating in the election of the leadership and promoted knowledge of the
sciences, philosophy, and the arts. The Ethical Culture movement was founded in 1876. The movement's founder, Felix Adler, a former member of the Free Religious
Association, conceived of Ethical Culture as a new religion that would retain the ethical message at the heart of all religions. Ethical Culture was religious
in the sense of playing a defining role in people's lives and addressing issues of ultimate concern.
</item 75>

<item 76>
Margaret Doherty
Margaret Doherty (born c. 1951) is an American politician and a Democratic member of the Oregon House of Representatives representing District 35 since her
September 21, 2009 appointment by Multnomah and Washington County Commissioners to fill the vacancy caused by the resignation of Larry Galizio.
</item 76>

<item 77>
Eleanor Swift
Upon graduating from Yale Law School, Eleanor Swift clerked for Judge M. Joseph Blumenfeld of the U.S. District Court in Hartford and for Chief Judge David L.
Bazelon of the U.S. Court of Appeals for the D.C. Circuit. She then practiced in Houston with the firm of Vinson & Elkins.
</item 77>

<item 78>
Debbie Wasserman Schultz
Deborah Wasserman Schultz (; born September 27, 1966) is an American politician serving as the U.S. Representative for Florida's 23rd congressional district,
first elected to Congress in 2004. A Democrat, she is a past Chair of the Democratic National Committee.
</item 78>

<item 79>
American Counseling Association
The nonprofit organization serves more than 55,000 members from various practice settings, including mental health counseling, marriage and family counseling,
addictions and substance use disorder counseling, school counseling, rehabilitation counseling, and career and employment counseling. Counseling professors and
students are also represented.
</item 79>

<item 80>
Betty Friedan
Betty Friedan ( February 4, 1921 – February 4, 2006) was an American feminist writer and activist. A leading figure in the women's movement in the United
States, her 1963 book The Feminine Mystique is often credited with sparking the second wave of American feminism in the 20th century. In 1966, Friedan
co-founded and was elected the first president of the National Organization for Women (NOW), which aimed to bring women "into the mainstream of American society
now [in] fully equal partnership with men."
</item 80>

<item 81>
Helen Epstein (HIV/AIDS journalist)
Helen Epstein (born 1961) is an American writer, molecular biologist, and independent consultant specializing in public health in developing countries. She has
conducted research on reproductive health and AIDS in Africa for such organizations as the Rockefeller Foundation, the Population Council, and Human Rights
Watch, and her articles have appeared in "The New York Review of Books", "The New York Times Magazine", "Granta Magazine", and many other publications. Her
research interests include the right to health care in developing countries and the relationship between poverty and health in industrialized countries.
</item 81>

<item 82>
Models of communication
Models of communication are conceptual models used to explain the human communication process. The first major model for communication was developed in 1948 by
Claude Elwood Shannon and published with an introduction by Warren Weaver for Bell Laboratories. Following the basic concept, communication is the process of
sending and receiving messages or transferring information from one part (sender) to another (receiver).
</item 82>

<item 83>
Esther Barsel
Esther Barsel (born 17 October 1924, in Raguva, Lithuania; died 6 October 2008, in Johannesburg) was a South African political activist and long-standing member
of the South African Communist Party (SACP). She was a member of both her local African National Congress branch and the SACP's Johannesburg Central Branch.
</item 83>

<item 84>
Aurel Braun
Aurel Braun is Professor of International Relations and Political Science at the University of Toronto. He is also a senior member of the Centre for Eurasian,
Russian and East European Studies and of the Centre for International Studies, and a Fellow and Senator of Trinity College at the University of Toronto. Braun
has twice been appointed a Visiting Scholar at the Hoover Institution, Stanford University. Braun received his Ph.D. in international relations from the London
School of Economics (London, England). He is a Canadian citizen.
</item 84>

<item 85>
The Journal of Life Sciences
The Journal of Life Sciences is a full-color bimonthly American magazine and daily website published in San Francisco since May 2007. Owned by Burrill & Company
and the California Healthcare Institute , TJOLS reports on how developments in the life sciences affect society, business, and policy.
</item 85>

<item 86>
The Review of Communication
The Review of Communication is a peer-reviewed online academic journal which is published by Routledge for the National Communication Association. It publishes
scholarship that advances the discipline of communication through the study of major themes that cross the disciplinary sub-fields. The current editor is Pat J.
Gehrke.
</item 86>

<item 87>
Hillary Clinton
Raised in the Chicago suburb of Park Ridge, Clinton graduated from Wellesley College in 1969 and earned a Juris Doctor from Yale Law School in 1973. After
serving as a congressional legal counsel, she moved to Arkansas and married future president Bill Clinton in 1975; the two had met at Yale. In 1977, she
co-founded Arkansas Advocates for Children and Families. She was appointed the first female chair of the Legal Services Corporation in 1978, and became the
first female partner at Little Rock's Rose Law Firm the following year. As First Lady of Arkansas, she led a task force whose recommendations helped reform
Arkansas's public schools.
</item 87>

<item 88>
North American Free Trade Agreement
Prior to sending it to the United States Senate Clinton added two side agreements, The North American Agreement on Labor Cooperation (NAALC) and the North
American Agreement on Environmental Cooperation (NAAEC), to protect workers and the environment, plus allay the concerns of many House members. It also required
U.S. partners to adhere to environmental practices and regulations similar to its own.
</item 88>

<item 89>
Samuel Estreicher
Samuel Estreicher (born 1948) is Dwight D. Opperman Professor of Law at New York University School of Law, director of its Center for Labor and Employment and
co-director of its Institute of Judicial Administration. He has published scores of articles and several books on labor law, employment law, employment
discrimination law, U.S. foreign relations law, international law, and Supreme Court decisionmaking.
</item 89>

<item 90>
Age of Enlightenment
Francesco Algarotti, writing for a growing female audience, published Il Newtonianism per le dame, which was a tremendously popular work and was translated from
Italian into English by Elizabeth Carter. A similar introduction to Newtonianism for women was produced by Henry Pembarton. His A View of Sir Isaac Newton's
Philosophy was published by subscription. Extant records of subscribers show that women from a wide range of social standings purchased the book, indicating the
growing number of scientifically inclined female readers among the middling class. During the Enlightenment, women also began producing popular scientific works
themselves. Sarah Trimmer wrote a successful natural history textbook for children titled The Easy Introduction to the Knowledge of Nature (1782), which was
published for many years after in eleven editions.
</item 90>

<item 91>
Internet Society
The Internet Society (ISOC) is an American nonprofit organization founded in 1992 to provide leadership in Internet-related standards, education, access, and
policy. Its mission is "to promote the open development, evolution and use of the Internet for the benefit of all people throughout the world".
</item 91>

<item 92>
Canadian Political Science Association
The Canadian Political Science Association (Association canadienne de science politique) is an organization of political scientists in Canada. It is a bilingual
organization and publishes the bilingual journal "Canadian Journal of Political Science (Revue canadienne de science politique)". The organization is
headquartered in Ottawa, Ontario and has an annual convention in conjunction with the Canadian Federation for the Humanities and Social Sciences.
</item 92>

<item 93>
Jane Stafford
Jane Stafford (1899–1991) was an American medical writer and chemist. She wrote a nationally syndicated newspaper column called "Your Health - Here's How" and
worked for Science Service. She wrote about cancer, polio, heart disease, influenza, sexually transmitted disease, and vitamins.
</item 93>

<item 94>
Barbara Wootton, Baroness Wootton of Abinger
Barbara Wootton, Baroness Wootton of Abinger CH (14 April 1897 – 11 July 1988) was a British sociologist and criminologist. She was one of the first four life
peers appointed under the Life Peerages Act 1958. She was President of the British Sociological Association from 1959 to 1964.
</item 94>

<item 95>
Communalism Combat
Communalism Combat is a monthly magazine published by Sabrang Communications since August 1993. The magazine is edited by husband wife team of Javed Anand and
Teesta Setalvad.
</item 95>

<item 96>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 96>

<item 97>
Peggy Wehmeyer
Margaret "Peggy" Wehmeyer (born 1955) is an American journalist who served for seven years as the religion correspondent on the ABC news television network,
before becoming the host and editor of World Vision Report.
</item 97>

<item 98>
The Astronomical Journal
The Astronomical Journal (often abbreviated "AJ" in scientific papers and references) is a peer-reviewed monthly scientific journal owned by the American
Astronomical Society and currently published by IOP Publishing. It is one of the premier journals for astronomy in the world. Until 2008, the journal was
published by the University of Chicago Press on behalf of the American Astronomical Society. The reasons for the change were given by the society as the desire
of the University of Chicago Press to revise its financial arrangement and their plans to change from the particular software that had been developed in-house.
The other two publications of the society, the "Astrophysical Journal" and its supplement series, followed in January 2009.
</item 98>

<item 99>
Asima Chatterjee
Asima Chatterjee (23 September 1917 – 22 November 2006) was an Indian organic chemist noted for her work in the fields of organic chemistry and phytomedicine.
Her most notable work includes research on vinca alkaloids, the development of anti-epileptic drugs, and development of anti-malarial drugs. She also authored a
considerable volume of work on medicinal plants of the Indian subcontinent. She was the first woman to receive a Doctorate of Science from an Indian university.
</item 99>

<item 100>
541 Deborah
Deborah (minor planet designation: 541 Deborah) is a minor planet orbiting the Sun. It was discovered by Max Wolf on August 4, 1904. The semi-major axis of the
orbit lies just inside the 5/2 Kirkwood gap, located at 2.824 AU. It was named after the biblical character Deborah.
</item 100>
=== END ITEM id=6f931bc63fdf111f ===

=== ITEM id=7b0bc87532aa2ff2 ===
Gold sentences and facts:
Sentence 0: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 0.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 0.1: The dynasty regrouped and defeated Siam in 1614.
  Fact 0.2: The dynasty restored a smaller, more manageable kingdom.
  Fact 0.3: The restored kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 0.4: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 0.5: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 0.6: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 0.7: The trade and secular administrative reforms of the Toungoo dynasty built a prosperous economy for more than 80 years.
  Fact 0.8: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 0.9: From the 1720s onward, the kingdom faced a nagging rebellion in Lan Na.
  Fact 0.10: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 0.11: Hanthawaddy forces sacked Ava in 1752.
  Fact 0.12: The sacking of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 1: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 1.0: Myanmar, also known as Burma, is the northwestern-most country of mainland Southeast Asia.
  Fact 1.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 1.2: Myanmar lies along the Indian and Eurasian Plates, to the southeast of the Himalayas.
  Fact 1.3: The Bay of Bengal is to the west of Myanmar.
  Fact 1.4: The Andaman Sea is to the south of Myanmar.
  Fact 1.5: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 2: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 2.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 2.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 2.2: The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 2.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 2.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern.
  Fact 2.5: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 3: Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
  Fact 3.0: Route 3 is an important link in the north of Laos between China and Thailand.
  Fact 3.1: Route 3 is 197 km long.
  Fact 3.2: Route 3 begins in the provincial capital Luang Namtha, Louang Namtha Province, Laos.
  Fact 3.3: Route 3 runs southwestwards.
  Fact 3.4: Route 3 reaches the provincial capital of Ban Houayxay, Bokeo Province, on the river Mekong.
  Fact 3.5: On completion of the Fourth Thai-Lao Friendship Bridge, Route 3 will end at Ban Houayxay.
  Fact 3.6: China is interested in improving traffic routes to Southeast Asia, to be financed together with Thailand.
  Fact 3.7: China has the main share in the expansion of highways in Laos.
  Fact 3.8: The Laotian section of Route 3 is part of the Kunming–Bangkok Expressway.
  Fact 3.9: The Laotian section of Route 3 is part of the Asian Highway AH3.

Retrieved items:
<item 1>
Myanmar
The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper
Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well
into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly
reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s
onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the
Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
</item 1>

<item 2>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 2>

<item 3>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 3>

<item 4>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 4>

<item 5>
Bodindecha
Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok
Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the
"Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane
(เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
</item 5>

<item 6>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 6>

<item 7>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 7>

<item 8>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 8>

<item 9>
Myanmar
The most common way for travellers to enter the country seems to be by air. According to the website Lonely Planet, getting into Myanmar is problematic: "No bus
or train service connects Myanmar with another country, nor can you travel by car or motorcycle across the border – you must walk across.", and states that, "It
is not possible for foreigners to go to/from Myanmar by sea or river." There are a small number of border crossings that allow the passage of private vehicles,
such as the border between Ruili (China) to Mu-se, the border between Htee Kee (Myanmar) and Ban Phu Nam Ron (Thailand) (the most direct border between Dawei
and Kanchanaburi), and the border between Myawaddy (Myanmar) and Mae Sot (Thailand). At least one tourist company has successfully run commercial overland
routes through these borders since 2013. "From Mae Sai (Thailand) you can cross to Tachileik, but can only go as far as Kengtung. Those in Thailand on a visa
run can cross to Kawthaung but cannot venture farther into Myanmar."
</item 9>

<item 10>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 10>
=== END ITEM id=7b0bc87532aa2ff2 ===
