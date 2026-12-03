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

This file has 10 items.

=== ITEM id=d96f4977ff85aa52 ===
Gold sentences and facts:
Sentence 0: The 2017 U.S. News & World Report's ``Best Law School Rankings ''ranked the FIU College of Law at 100 in the United States. This represents an increase of more than 51 spots since 2009.
  Fact 0.0: The 2017 U.S. News & World Report's "Best Law School Rankings" ranked the FIU College of Law at 100 in the United States.
  Fact 0.1: This ranking represents an increase of more than 51 spots since 2009.
Sentence 1: Abraham D. Lavender (born 1940) is a professor of Sociology at Florida International University in Miami, Florida, where his special areas of interest include ethnic relations, Judaica, political sociology, urban sociology, the sociology of sexuality, and social deviance. He is Editor in Chief of the 'Journal of Spanish, Portuguese, and Italian Crypto Jews', and is past president of the Society for Crypto-Judaic Studies. He has previously been a professor of sociology at St. Mary's College in Maryland, and at the University of Miami. He has taught at FIU since 1990.
  Fact 1.0: Abraham D. Lavender was born in 1940.
  Fact 1.1: Abraham D. Lavender is a professor of Sociology at Florida International University in Miami, Florida.
  Fact 1.2: Abraham D. Lavender's special areas of interest include ethnic relations, Judaica, political sociology, urban sociology, the sociology of sexuality, and social deviance.
  Fact 1.3: Abraham D. Lavender is Editor in Chief of the 'Journal of Spanish, Portuguese, and Italian Crypto Jews'.
  Fact 1.4: Abraham D. Lavender is past president of the Society for Crypto-Judaic Studies.
  Fact 1.5: Abraham D. Lavender was previously a professor of sociology at St. Mary's College in Maryland.
  Fact 1.6: Abraham D. Lavender was previously a professor of sociology at the University of Miami.
  Fact 1.7: Abraham D. Lavender has taught at FIU since 1990.

Retrieved items:
<item 1>
Washington University in St. Louis
Washington University School of Law offers joint-degree programs with the Olin Business School, the Graduate School of Arts and Sciences, the School of
Medicine, and the School of Social Work. It also offers an LLM in Intellectual Property and Technology Law, an LLM in Taxation, an LLM in US Law for Foreign
Lawyers, a Master of Juridical Studies (MJS), and a Juris Scientiae Doctoris (JSD). The law school offers 3 semesters of courses in the Spring, Summer, and
Fall, and requires at least 85 hours of coursework for the JD.
</item 1>

<item 2>
Washington University in St. Louis
In the 2015 US News & World Report America's Best Graduate Schools, the law school is ranked 18th nationally, out of over 180 law schools. In particular, its
Clinical Education Program is currently ranked 4th in the nation. This year, the median score placed the average student in the 96th percentile of test takers.
The law school offers a full-time day program, beginning in August, for the J.D. degree. The law school is located in a state-of-the-art building,
Anheuser-Busch Hall (opened in 1997). The building combines traditional architecture, a five-story open-stacks library, an integration of indoor and outdoor
spaces, and the latest wireless and other technologies. National Jurist ranked Washington University 4th among the "25 Most Wired Law Schools."
</item 2>

<item 3>
Abraham Lavender
Abraham D. Lavender (born 1940) is a professor of Sociology at Florida International University in Miami, Florida, where his special areas of interest include
ethnic relations, Judaica, political sociology, urban sociology, the sociology of sexuality, and social deviance. He is Editor in Chief of the 'Journal of
Spanish, Portuguese, and Italian Crypto Jews', and is past president of the Society for Crypto-Judaic Studies. He has previously been a professor of sociology
at St. Mary's College in Maryland, and at the University of Miami. He has taught at FIU since 1990.
</item 3>

<item 4>
Harvard University
Harvard has been highly ranked by many university rankings. In particular, it has consistently topped the Academic Ranking of World Universities (ARWU) since
2003, and the THE World Reputation Rankings since 2011, when the first time such league tables were published. When the QS and Times were published in
partnership as the THE-QS World University Rankings during 2004-2009, Harvard had also been regarded the first in every year. The University's undergraduate
program has been continuously among the top two in the U.S. News & World Report. In 2014, Harvard topped the University Ranking by Academic Performance (URAP).
It was ranked 8th on the 2013-2014 PayScale College Salary Report and 14th on the 2013 PayScale College Education Value Rankings. From a poll done by The
Princeton Review, Harvard is the second most commonly named "dream college", both for students and parents in 2013, and was the first nominated by parents in
2009. In 2011, the Mines ParisTech : Professional Ranking World Universities ranked Harvard 1st university in the world in terms of number of alumni holding CEO
position in Fortune Global 500 companies.
</item 4>

<item 5>
Brigham Young University
In 2009, the university's Marriott School of Management received a No. 5 ranking by BusinessWeek for its undergraduate programs, and its MBA program was ranked
by several sources: No. 22 ranking by BusinessWeek, No. 16 by Forbes, and No. 29 by U.S. News & World Report. Among regional schools the MBA program was ranked
No. 1 by The Wall Street Journal's most recent ranking (2007), and it was ranked No. 92 among business schools worldwide in 2009 by Financial Times. For 2009,
the university's School of Accountancy, which is housed within the Marriott School, received two No. 3 rankings for its undergraduate program—one by Public
Accounting Report and the other by U.S. News & World Report. The same two reporting agencies also ranked the school's MAcc program No. 3 and No. 8 in the
nation, respectively. In 2010, an article in the Wall Street Journal listing institutions whose graduates were the top-rated by recruiters ranked BYU No. 11.
Using 2010 fiscal year data, the Association of University Technology Managers ranked BYU No.
</item 5>

<item 6>
University of Kansas
The city management and urban policy program was ranked first in the nation, and the special education program second, by U.S. News & World Report's 2016
rankings. USN&WR also ranked several programs in the top 25 among U.S. universities.
</item 6>

<item 7>
Florida International University College of Law
The 2017 U.S. News & World Report's ``Best Law School Rankings ''ranked the FIU College of Law at 100 in the United States. This represents an increase of more
than 51 spots since 2009.
</item 7>

<item 8>
Brigham Young University
For 2016, U.S. News & World Report ranked BYU as tied for 66th for national universities in the United States. A 2013 Quarterly Journal of Economics study of
where the nation's top high school students choose to enroll ranked BYU No. 21 in its peer-reviewed study. The Princeton Review has ranked BYU the best value
for college in 2007, and its library is consistently ranked in the nation's top ten — No. 1 in 2004 and No. 4 in 2007. BYU is also ranked No. 19 in the U.S.
News and World Report's "Great Schools, Great Prices" lineup, and No. 12 in lowest student-incurred debt. Due in part to the school's emphasis on undergraduate
research, in rankings for 2008-2009, BYU was ranked No. 10 nationally for the number of students who go on to earn PhDs, No. 1 nationally for students who go on
to dental school, No. 6 nationally for students who go on to law school, and No. 10 nationally for students who go on to medical school.
</item 8>

<item 9>
Samuel Estreicher
Samuel Estreicher (born 1948) is Dwight D. Opperman Professor of Law at New York University School of Law, director of its Center for Labor and Employment and
co-director of its Institute of Judicial Administration. He has published scores of articles and several books on labor law, employment law, employment
discrimination law, U.S. foreign relations law, international law, and Supreme Court decisionmaking.
</item 9>

<item 10>
Affirmative action in the United States
UCLA professor Richard H. Sander published an article in the November 2004 issue of the Stanford Law Review that questioned the effectiveness of racial
preferences in law schools. He noted that, prior to his article, there had been no comprehensive study on the effects of affirmative action. The article
presents a study that shows that half of all black law students rank near the bottom of their class after the first year of law school and that black law
students are more likely to drop out of law school and to fail the bar exam. The article offers a tentative estimate that the production of new black lawyers in
the United States would grow by eight percent if affirmative action programs at all law schools were ended. Less qualified black students would attend less
prestigious schools where they would be more closely matched in abilities with their classmates and thus perform relatively better. Sander helped to develop a
socioeconomically-based affirmative action plan for the UCLA School of Law after the passage of Proposition 209 in 1996, which prohibited the use of racial
preferences by public universities in California. This change occurred after studies showed that the graduation rate of blacks at UCLA was 41%, compared to 73%
for whites.
</item 10>
=== END ITEM id=d96f4977ff85aa52 ===

=== ITEM id=a8f3a289d6aeb9de ===
Gold sentences and facts:
Sentence 0: "Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
  Fact 0.0: "Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen.
  Fact 0.1: "Never Gonna Fall in Love Again" was released as the second single from Carmen's self-titled debut solo album.
  Fact 0.2: "Never Gonna Fall in Love Again" peaked at number 11 on the US Billboard Hot 100 chart in June 1976.
  Fact 0.3: "Never Gonna Fall in Love Again" remained in the Top 40 for ten weeks.
  Fact 0.4: "Never Gonna Fall in Love Again" reached number one on the Billboard Easy Listening chart.
  Fact 0.5: In Canada, "Never Gonna Fall in Love Again" was a number-one hit on both charts.
Sentence 1: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 1.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina.
  Fact 1.1: Gold Hill is near the Cabarrus County line.
  Fact 1.2: Gold Hill is situated near the Yadkin River.
  Fact 1.3: Gold Hill is served by U.S. Highway 52 and Old Beatty Ford Road.
  Fact 1.4: Gold was found in Gold Hill, a small town outside Salisbury, in the 19th century.
Sentence 2: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 2.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States.
  Fact 2.1: The population of Cleveland was 871 at the 2010 census.
Sentence 3: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 3.0: The Definitive Collection is a 1997 greatest hits compilation album.
  Fact 3.1: The Definitive Collection compiles all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen.
  Fact 3.2: The Definitive Collection features five hits by the Raspberries.
  Fact 3.3: The Raspberries are a power pop group which Eric Carmen led in the early 1970s.
  Fact 3.4: The Definitive Collection contains Eric Carmen's versions of two major hits which he wrote for Shaun Cassidy.
  Fact 3.5: The Definitive Collection contains two popular songs from the movie "Dirty Dancing".
  Fact 3.6: The Definitive Collection contains Eric Carmen's greatest hit, "All By Myself".

Retrieved items:
<item 1>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 1>

<item 2>
Give My Love to Rose
Give My Love to Rose is a country song by Johnny Cash, which he recorded together with the Tennessee Two at Sun Records under the production of Sam Phillips in
1957. The song was released in August of the same year as the B - side of the single ``Home of the Blues ''(Sun 279), which reached No. 3 in the Country Jockey
charts and No. 5 in the Country & Western Chart.`` Give My Love To Rose'' reached No. 13 in the Country & Western Chart.
</item 2>

<item 3>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 3>

<item 4>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 4>

<item 5>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 5>

<item 6>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 6>

<item 7>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 7>

<item 8>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 8>

<item 9>
Back to the Future (soundtrack)
``The Washington Post ''- Composed by John Philip Sousa`` Mr. Sandman'' - Performed by The Four Aces ``The Ballad of Davy Crockett ''- Performed by Fess
Parker`` Pledging My Love'' - Performed by Johnny Ace ``Out the Window ''- Performed by Edward Van Halen
</item 9>

<item 10>
Take Me Home, Country Roads
vinyl singles Audio sample file help
</item 10>
=== END ITEM id=a8f3a289d6aeb9de ===

=== ITEM id=340e3a690f666b94 ===
Gold sentences and facts:
Sentence 0: Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England Book Awards in 1997.
  Fact 0.0: Berg was born in Saint Paul, Minnesota, USA.
  Fact 0.1: Berg lived in Boston before living in Chicago.
  Fact 0.2: Berg studied English at the University of Minnesota.
  Fact 0.3: Berg later ended up with a nursing degree.
  Fact 0.4: Berg's writing career started when she won an essay contest in Parents magazine.
  Fact 0.5: Berg's novels have sold in large numbers since her debut novel in 1993.
  Fact 0.6: Berg's novels have received several awards and nominations since her debut novel in 1993.
  Fact 0.7: Some critics have tagged Berg's novels as sentimental.
  Fact 0.8: Berg won the New England Book Awards in 1997.
Sentence 1: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 1.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 1.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 1.2: The Mississippi River flows entirely in the United States.
  Fact 1.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 1.4: The Mississippi River rises in northern Minnesota.
  Fact 1.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km).
  Fact 1.6: The Mississippi River flows to the Mississippi River Delta at the Gulf of Mexico.
  Fact 1.7: The Mississippi River has many tributaries.
  Fact 1.8: The Mississippi's watershed drains all or parts of 31 U.S. states.
  Fact 1.9: The Mississippi's watershed drains all or parts of 2 Canadian provinces.
  Fact 1.10: The Mississippi's watershed lies between the Rocky and Appalachian Mountains.
  Fact 1.11: The Mississippi ranks as the fourth-longest river in the world.
  Fact 1.12: The Mississippi ranks as the fifteenth-largest river in the world by discharge.
  Fact 1.13: The Mississippi River borders or passes through Minnesota.
  Fact 1.14: The Mississippi River borders or passes through Wisconsin.
  Fact 1.15: The Mississippi River borders or passes through Iowa.
  Fact 1.16: The Mississippi River borders or passes through Illinois.
  Fact 1.17: The Mississippi River borders or passes through Missouri.
  Fact 1.18: The Mississippi River borders or passes through Kentucky.
  Fact 1.19: The Mississippi River borders or passes through Tennessee.
  Fact 1.20: The Mississippi River borders or passes through Arkansas.
  Fact 1.21: The Mississippi River borders or passes through Mississippi.
  Fact 1.22: The Mississippi River borders or passes through Louisiana.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the Mississippi River's confluence with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul.
  Fact 2.3: Saint Paul is the state's capital.
  Fact 2.4: Minneapolis is abundantly rich in water.
  Fact 2.5: Minneapolis has 13 lakes.
  Fact 2.6: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.7: Many of Minneapolis's water features are connected by parkways in the Chain of Lakes.
  Fact 2.8: Many of Minneapolis's water features are connected by the Grand Rounds National Scenic Byway.
  Fact 2.9: Minneapolis was once the world's flour milling capital.
  Fact 2.10: Minneapolis was once a hub for timber.
  Fact 2.11: Minneapolis and its surrounding region are the primary business center between Chicago and Seattle.
  Fact 2.12: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.13: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.14: Minneapolis is an integral link to the global economy.
  Fact 2.15: Minneapolis is categorized as a global city.
Sentence 3: Newgate School is a post-secondary non-profit vocational-technical school for residents of Minneapolis and Saint Paul, Minnesota and the surrounding area. Newgate provides tuition-free automotive vocational training and technical career placement opportunities for low income adults. It offers professional automotive technical certification in three areas: Auto-body Repair, Auto mechanics and Detailing. Graduates are qualified to work as career apprentices in the auto services industry. Newgate’s practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings or for whom English is a second language. In 1981, Newgate pioneered the concept of using the sales of car donations as the single funding source for the school, thereby eliminating the dependence on tax-based government funding for support. Newgate began its Wheels for Women Program in 1996. Donated cars are repaired by the students and provided at no cost to single moms referred by social service agencies like the Jeremiah Program or Lutheran Social Services. Newgate provides approximately 50 cars per year through the Wheels program. In 2004, with bonds financed by the City of Minneapolis, the school constructed a new modern training facility and expanded its Auto Mechanics Training program.
  Fact 3.0: Newgate School is a post-secondary non-profit vocational-technical school.
  Fact 3.1: Newgate School serves residents of Minneapolis and Saint Paul, Minnesota and the surrounding area.
  Fact 3.2: Newgate provides tuition-free automotive vocational training for low income adults.
  Fact 3.3: Newgate provides technical career placement opportunities for low income adults.
  Fact 3.4: Newgate offers professional automotive technical certification in Auto-body Repair.
  Fact 3.5: Newgate offers professional automotive technical certification in Auto mechanics.
  Fact 3.6: Newgate offers professional automotive technical certification in Detailing.
  Fact 3.7: Graduates of Newgate are qualified to work as career apprentices in the auto services industry.
  Fact 3.8: Newgate's practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings.
  Fact 3.9: Newgate's practical, hands-on approach to teaching technical skills is highly successful with students for whom English is a second language.
  Fact 3.10: In 1981, Newgate pioneered using the sales of car donations as the single funding source for the school.
  Fact 3.11: Newgate's use of car donation sales as its single funding source eliminated dependence on tax-based government funding for support.
  Fact 3.12: Newgate began its Wheels for Women Program in 1996.
  Fact 3.13: Donated cars are repaired by Newgate students.
  Fact 3.14: Donated cars are provided at no cost to single moms.
  Fact 3.15: The single moms are referred by social service agencies like the Jeremiah Program.
  Fact 3.16: The single moms are referred by social service agencies like Lutheran Social Services.
  Fact 3.17: Newgate provides approximately 50 cars per year through the Wheels program.
  Fact 3.18: In 2004, Newgate constructed a new modern training facility with bonds financed by the City of Minneapolis.
  Fact 3.19: In 2004, Newgate expanded its Auto Mechanics Training program.

Retrieved items:
<item 1>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2016, the city's estimated population was
304,442. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.52 million
residents.
</item 1>

<item 2>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2017, the city's estimated population was
309,180. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.6 million
residents.
</item 2>

<item 3>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 3>

<item 4>
10th Avenue Bridge
The 10th Avenue Bridge crosses the Mississippi River near downtown Minneapolis, Minnesota and also in proximity to the University of Minnesota. The bridge was
formerly called the Cedar Avenue Bridge from days prior to the construction of the I-35W bridge when it connected to Cedar Ave. The bridge connects 10th Avenue
Southeast, on the east side of the Mississippi River to 19th Avenue South, on the west side. The bridge is considered the crowning achievement of Minneapolis
city engineer Kristoffer Olsen Oustad, who was one of four prominent Norwegian-American men who designed major structures in the region. It was added to the
National Register of Historic Places in 1989, and also marks the downstream boundary of the Saint Anthony Falls Historic District. During the days immediately
following the I-35W bridge collapse, the 10th Avenue Bridge was closed to traffic, then later reopened; it was one of the most used locations from which to view
the wreckage and the recovery efforts.
</item 4>

<item 5>
I-35W Saint Anthony Falls Bridge
The I-35W Saint Anthony Falls Bridge crosses the Saint Anthony Falls of the Mississippi River in Minneapolis, Minnesota in the U.S., carrying north-south
traffic on Interstate Highway 35W. The ten-lane bridge replaced the I-35W Mississippi River bridge, which collapsed on August 1, 2007. It was planned and is
maintained by the Minnesota Department of Transportation (Mn/DOT). The planning, design, and construction processes were completed more quickly than normal
because Interstate 35W is a critical artery for commuters and truck freight. The bridge opened September 18, 2008, well ahead of the original goal of December
24.
</item 5>

<item 6>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 6>

<item 7>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 7>

<item 8>
Mississippi River
The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system.
Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320
miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S.
states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the
world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas,
Mississippi, and Louisiana.
</item 8>

<item 9>
Mississippi River
The Mississippi River has the world's fourth - largest drainage basin (``watershed ''or`` catchment''). The basin covers more than 1,245,000 square miles
(3,220,000 km), including all or parts of 31 U.S. states and two Canadian provinces. The drainage basin empties into the Gulf of Mexico, part of the Atlantic
Ocean. The total catchment of the Mississippi River covers nearly 40% of the landmass of the continental United States. The highest point within the watershed
is also the highest point of the Rocky Mountains, Mount Elbert at 14,440 feet (4,400 m).
</item 9>

<item 10>
Sauk Rapids Regional Bridge
The Sauk Rapids Regional Bridge is a bridge spanning the Mississippi River in the U. S. city of Sauk Rapids, Minnesota. Construction began on September 26,
2005; the bridge was completed in September 2007 and opened to traffic on October 23, 2007. The official dedication and ribbon-cutting ceremony took place on
November 16, 2007. The bridge replaced the former Sauk Rapids Bridge, located a short distance downriver, which was demolished in the fall and winter of
2007-2008.
</item 10>
=== END ITEM id=340e3a690f666b94 ===

=== ITEM id=1f6222a6b7ef2ec3 ===
Gold sentences and facts:
Sentence 0: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 0.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 0.1: Minneapolis lies just north of the river's confluence with the Minnesota River.
  Fact 0.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 0.3: The city is abundantly rich in water.
  Fact 0.4: The city has 13 lakes.
  Fact 0.5: The city has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 0.6: Many of the city's water features are connected by parkways in the Chain of Lakes.
  Fact 0.7: Many of the city's water features are connected by the Grand Rounds National Scenic Byway.
  Fact 0.8: Minneapolis was once the world's flour milling capital.
  Fact 0.9: Minneapolis was a hub for timber.
  Fact 0.10: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 0.11: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 0.12: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 0.13: Minneapolis is an integral link to the global economy.
  Fact 0.14: Minneapolis is categorized as a global city.
Sentence 1: The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the Mississippi River at the city of Cairo, Illinois.
  Fact 1.0: The river then follows a roughly southwest and then west-northwest course until Cincinnati.
  Fact 1.1: Beyond Cincinnati, the river bends to a west-southwest course for most of its length.
  Fact 1.2: The river forms the northern borders of West Virginia and Kentucky.
  Fact 1.3: The river forms the southern borders of Ohio, Indiana and Illinois.
  Fact 1.4: The river joins the Mississippi River at the city of Cairo, Illinois.
Sentence 2: A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger that has the cheese inside the meat patty instead of on top, resulting in a melted core of cheese within the patty. Two bars in Minneapolis claim to be the inventor of the burger, though other bars and restaurants have created their own interpretations on the style.
  Fact 2.0: A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger.
  Fact 2.1: In a Juicy Lucy, the cheese is inside the meat patty instead of on top.
  Fact 2.2: A Juicy Lucy results in a melted core of cheese within the patty.
  Fact 2.3: Two bars in Minneapolis claim to be the inventor of the burger.
  Fact 2.4: Other bars and restaurants have created their own interpretations of the style.

Retrieved items:
<item 1>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 1>

<item 2>
Sleepy Eye Creek
Sleepy Eye Creek is a tributary of the Cottonwood River of Minnesota, the United States. Via the Cottonwood River, its water flows to the Minnesota River and
eventually the Mississippi River.
</item 2>

<item 3>
Upper Mississippi River Valley AVA
The Upper Mississippi River Valley AVA is an American Viticultural Area covering 29,914 square miles (77,477 square kilometers, or 19,144,960 acres) located
along the Upper Mississippi River and its tributaries in northwest Illinois, northeast Iowa, southeast Minnesota and southwest Wisconsin. Certified by the
United States Department of the Treasury's Alcohol and Tobacco Tax and Trade Bureau on July 22, 2009, it is the largest AVA in the United States. The AVA
encompasses an area 50 times larger than the Bordeaux wine regions of France.
</item 3>

<item 4>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 4>

<item 5>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 5>

<item 6>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 6>

<item 7>
Marquette–Joliet Bridge
The Marquette–Joliet Bridge is a bridge crossing the Mississippi River, connecting Marquette, Iowa and Prairie du Chien, Wisconsin. Local residents refer to the
bridge as the Prairie Bridge or the Marquette Bridge; both terms are used equally.
</item 7>

<item 8>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 8>

<item 9>
Allegheny River
The Allegheny River (/ ˌæləˈɡeɪni / AL - ə - GAY - nee) is a principal tributary of the Ohio River; it is located in the Eastern United States. The Allegheny
River joins with the Monongahela River to form the Ohio River at the ``Point ''of Point State Park in Downtown Pittsburgh, Pennsylvania. The Allegheny River is,
by volume, the main headstream of the Ohio River.
</item 9>

<item 10>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 10>
=== END ITEM id=1f6222a6b7ef2ec3 ===

=== ITEM id=9ca8ecbcb7f3b2ac ===
Gold sentences and facts:
Sentence 0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 0.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 0.1: The Toronto Coach Terminal is located at 610 Bay Street, in the city's Downtown.
  Fact 0.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 0.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 0.4: The TTC managed the station directly until July 8, 2012.
  Fact 0.5: On July 8, 2012, the TTC leased the station out in its entirety to bus lines Coach Canada and Greyhound Canada.
  Fact 0.6: The lease to Coach Canada and Greyhound Canada was for $1.2 million annually.
  Fact 0.7: The terminal opened in 1931 as the Gray Coach Terminal.
  Fact 0.8: The Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC.
  Fact 0.9: The Gray Coach Terminal replaced an earlier open air terminal, Gray Line Terminal.
Sentence 1: Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew. It was released on September 18, 2007. The album is the first in a series entitled "Broken Social Scene Presents:", with each album in the series being a particular member's solo efforts, assisted by fellow Broken Social Scene members. Brendan Canning's album "Something for All of Us", the second in the series, was released in 2008.
  Fact 1.0: Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew.
  Fact 1.1: Spirit If... was released on September 18, 2007.
  Fact 1.2: Spirit If... is the first album in a series entitled 'Broken Social Scene Presents:'.
  Fact 1.3: Each album in the 'Broken Social Scene Presents:' series is a particular member's solo effort, assisted by fellow Broken Social Scene members.
  Fact 1.4: Brendan Canning's album 'Something for All of Us' is the second album in the series.
  Fact 1.5: Brendan Canning's album 'Something for All of Us' was released in 2008.
Sentence 2: Kevin Drew (born September 9, 1976) is a Canadian musician and songwriter who, together with Brendan Canning, founded the expansive Toronto baroque-pop collective Broken Social Scene. He was also part of the lesser-known KC Accidental, which consisted of Drew and Charles Spearin, another current member of Broken Social Scene.
  Fact 2.0: Kevin Drew was born on September 9, 1976.
  Fact 2.1: Kevin Drew is a Canadian musician and songwriter.
  Fact 2.2: Kevin Drew, together with Brendan Canning, founded the expansive Toronto baroque-pop collective Broken Social Scene.
  Fact 2.3: Kevin Drew was also part of the lesser-known KC Accidental.
  Fact 2.4: KC Accidental consisted of Kevin Drew and Charles Spearin.
  Fact 2.5: Charles Spearin is another current member of Broken Social Scene.

Retrieved items:
<item 1>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 1>

<item 2>
Spirit If...
Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew. It was released on September 18, 2007. The album is the first in a series
entitled "Broken Social Scene Presents:", with each album in the series being a particular member's solo efforts, assisted by fellow Broken Social Scene
members. Brendan Canning's album "Something for All of Us", the second in the series, was released in 2008.
</item 2>

<item 3>
Brock Zeman
Brock Zeman is a singer-songwriter from the Ottawa Valley based in Carleton Place, Ontario, Canada. He has released twelve albums and a live DVD/digital audio
release called The Pinball Sessions. He is known as a prolific performer having given more than two hundred live performances across North America every year
for the last decade.
</item 3>

<item 4>
Gavin Bradley
Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto who has worked with artists like Nelly Furtado, Tori Amos and Jane
Siberry. Fusing acoustic and electronic elements, his work is identifiable for its signature "warm" piano sound and live strings mixed with filtered
synthesizers and other electronic manipulations . Besides production, Bradley is a solo recording artist. His debut album 'Deep Freeze' was released on UMI
Records in 2006.
</item 4>

<item 5>
Born a Lion
Born A Lion is the debut album by Canadian rock band Danko Jones. The album debuted at #51 on the Canadian Albums Chart.
</item 5>

<item 6>
David Kristian
David Kristian has been involved in audio for media since the early 1980s, when he first started work as an animation and experimental filmmaker at a
New-Brunswick, Canada TV station. Upon relocating to Montreal, Kristian decided to abandon film-making in order to focus on a music career, first as a solo
artist, then as the keyboardist and synthesist for the group Psyche, with whom he recorded "The Influence" in Germany.
</item 6>

<item 7>
Kevin Drew
Kevin Drew (born September 9, 1976) is a Canadian musician and songwriter who, together with Brendan Canning, founded the expansive Toronto baroque-pop
collective Broken Social Scene. He was also part of the lesser-known KC Accidental, which consisted of Drew and Charles Spearin, another current member of
Broken Social Scene.
</item 7>

<item 8>
Sekou Lumumba
Sekou Lumumba is a Canadian musician, based in Toronto, who has been drummer for such artists and groups as The Illegal Jazz Poets, Thornley, Edwin & the
Pressure, Goodbye Glory, Ivana Santilli, Kardinal Offishall, Serena Ryder, 24-7 Spyz and Bedouin Soundclash.
</item 8>

<item 9>
Darlings (Kevin Drew album)
Darlings is the second solo album by Broken Social Scene co-founder Kevin Drew. It was released on March 18, 2014.
</item 9>

<item 10>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 10>
=== END ITEM id=9ca8ecbcb7f3b2ac ===

=== ITEM id=edc0b0890691d070 ===
Gold sentences and facts:
Sentence 0: Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was 1,890 at the 2010 census, up from 1,372 at the 2000 census.
  Fact 0.0: Los Alamos (Spanish for 'The Cottonwoods') is a census-designated place (CDP) in Santa Barbara County, California, United States.
  Fact 0.1: Although located in the Los Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community.
  Fact 0.2: Los Alamos is connected to other cities Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities.
  Fact 0.3: Los Alamos is northwest of Los Angeles.
  Fact 0.4: Los Alamos is south of San Francisco.
  Fact 0.5: The population of Los Alamos was 1,890 at the 2010 census.
  Fact 0.6: The population of Los Alamos was up from 1,372 at the 2000 census.
Sentence 1: KQBA (107.5 FM, "Outlaw Country") is an American radio station licensed to Los Alamos, New Mexico, and serving the Santa Fe area and northern New Mexico. It is owned by Hutton Broadcasting and has a country music format.
  Fact 1.0: KQBA (107.5 FM, 'Outlaw Country') is an American radio station.
  Fact 1.1: KQBA is licensed to Los Alamos, New Mexico.
  Fact 1.2: KQBA serves the Santa Fe area and northern New Mexico.
  Fact 1.3: KQBA is owned by Hutton Broadcasting.
  Fact 1.4: KQBA has a country music format.

Retrieved items:
<item 1>
KQBA
KQBA (107.5 FM, "Outlaw Country") is an American radio station licensed to Los Alamos, New Mexico, and serving the Santa Fe area and northern New Mexico. It is
owned by Hutton Broadcasting and has a country music format.
</item 1>

<item 2>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 2>

<item 3>
KPBD
KPBD (89.3 FM) is a defunct American non-commercial educational radio station that was licensed to serve the community of Big Spring, the county seat of Howard
County, Texas. The station's broadcast license was held by Paulino Bernal Evangelism. The station began broadcasting in June 2005 and went dark in May 2009
which led to the cancellation of the station's broadcast license in June 2011.
</item 3>

<item 4>
DXAQ-AM
DXAQ (1404 kHz Davao City) Kingdom Radio was a flagship AM station of ACQ-Kingdom Broadcasting Network in the Philippines. The station's studio is located along
Philippine-Japan Friendship Highway, Catitipan in Davao City.
</item 4>

<item 5>
KQSC
KQSC (1530 AM) is a radio station licensed to broadcast from Colorado Springs, Colorado, United States, with a daytime power of 15,000 watts, and can be heard
by day from the outskirts of Denver to the state's border with New Mexico.
</item 5>

<item 6>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 6>

<item 7>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 7>

<item 8>
KMJQ
KMJQ, (Majic 102.1), is an Urban Adult Contemporary-formatted radio station located in Houston, Texas. Owned by Radio One, it is one of the most well-programmed
heritage urban contemporary stations in the U.S. and has a strong listenership repertoire among listeners in Houston. Co-owned with KBXX and KROI, its studios
are located in the Greenway Plaza district, and its 100 kW transmitter is based outside Missouri City, Texas. It is one of the high-ranking stations in Greater
Houston, commanding a Top 5 position according to Arbitron, with KMJQ sometimes reaching number-one on many reports.
</item 8>

<item 9>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 9>

<item 10>
KABG
KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American
General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and
the transmitter tower is located west of Los Alamos, New Mexico.
</item 10>
=== END ITEM id=edc0b0890691d070 ===

=== ITEM id=6acd70db85cc7b7e ===
Gold sentences and facts:
Sentence 0: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 0.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 0.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 0.2: The Black Death ravaged Europe for three years.
  Fact 0.3: The Black Death continued on into Russia after ravaging Europe.
  Fact 0.4: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 0.5: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 0.6: Plague epidemics reduced London's population by 10 to 30% during those years.
  Fact 0.7: Over 10% of Amsterdam's population died in 1623–25.
  Fact 0.8: Over 10% of Amsterdam's population died again in 1635–36, 1655, and 1664.
  Fact 0.9: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 0.10: The plague of 1576–77 killed 50,000 in Venice.
  Fact 0.11: The 50,000 people killed by the plague of 1576–77 in Venice were almost a third of Venice's population.
  Fact 0.12: Late outbreaks in central Europe included the Italian Plague of 1629–1631.
  Fact 0.13: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 0.14: Late outbreaks in central Europe included the Great Plague of Vienna in 1679.
  Fact 0.15: Over 60% of Norway's population died in 1348–50.
  Fact 0.16: The last plague outbreak ravaged Oslo in 1654.
Sentence 1: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 1.0: Orlando furioso RV 819 is associated with Teatro San Angelo, Venice, 1714.
  Fact 1.1: Orlando furioso RV 819 is a three-act opera.
  Fact 1.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 1.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728).
  Fact 1.4: Vivaldi's better known Orlando furioso (RV 728) dates from 1727.
  Fact 1.5: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 1.6: Giovanni Alberto Ristori's Orlando furioso was very successfully staged by Vivaldi and his father's 'impresa' in 1713.
  Fact 1.7: Music from Giovanni Alberto Ristori's Orlando furioso survives in a few fragments retained in the score of RV 819.
  Fact 1.8: Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number.
  Fact 1.9: Peter Ryom catalogued the opera as RV Anh. 84.
  Fact 1.10: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.
Sentence 2: La fida ninfa ("The Faithful Nymph") is an opera by Antonio Vivaldi to a libretto by Scipione Maffei. The opera was first performed for the opening of the Teatro Filarmonico in Verona on 6 January 1732. Among the arias is "Alma oppressa de sorte crudele" ("Soul oppressed by cruel fate").
  Fact 2.0: La fida ninfa ('The Faithful Nymph') is an opera by Antonio Vivaldi.
  Fact 2.1: La fida ninfa has a libretto by Scipione Maffei.
  Fact 2.2: La fida ninfa was first performed for the opening of the Teatro Filarmonico in Verona.
  Fact 2.3: La fida ninfa was first performed on 6 January 1732.
  Fact 2.4: Among the arias of La fida ninfa is 'Alma oppressa de sorte crudele' ('Soul oppressed by cruel fate').

Retrieved items:
<item 1>
Antonio Vivaldi
Antonio Lucio Vivaldi (Italian: (anˈtɔːnjo ˈluːtʃo viˈvaldi); 4 March 1678 -- 28 July 1741) was an Italian Baroque musical composer, virtuoso violinist,
teacher, and cleric. Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across
Europe. He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas.
His best - known work is a series of violin concertos known as the Four Seasons.
</item 1>

<item 2>
La fida ninfa
La fida ninfa ("The Faithful Nymph") is an opera by Antonio Vivaldi to a libretto by Scipione Maffei. The opera was first performed for the opening of the
Teatro Filarmonico in Verona on 6 January 1732. Among the arias is "Alma oppressa de sorte crudele" ("Soul oppressed by cruel fate").
</item 2>

<item 3>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 3>

<item 4>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 4>

<item 5>
Giovanni Battista Lampugnani
Giovanni Battista Lampugnani (c. 1708 – 2 June 1786) was an Italian composer, born in Milan. He studied in Naples where he made his debut as a composer of opera
in 1732. In 1743 he went to London to take over the Opera from Baldassare Galuppi at the King's Theatre, but he soon returned to Milan. Lampugnani later became
the "maestro al cembalo" (meaning "master of the harpsichord") in 1779 at the Teatro alla Scala.
</item 5>

<item 6>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 6>

<item 7>
Black Death
It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of
reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary
by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually
extrapolated from figures from the clergy.
</item 7>

<item 8>
Orlando furioso (Vivaldi, 1714)
Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly
related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been
very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore,
Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
</item 8>

<item 9>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 9>

<item 10>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 10>
=== END ITEM id=6acd70db85cc7b7e ===

=== ITEM id=e434bfcafaa37a59 ===
Gold sentences and facts:
Sentence 0: Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England Book Awards in 1997.
  Fact 0.0: Berg was born in Saint Paul, Minnesota, USA.
  Fact 0.1: Berg lived in Boston before living in Chicago.
  Fact 0.2: Berg studied English at the University of Minnesota.
  Fact 0.3: Berg later ended up with a nursing degree.
  Fact 0.4: Berg's writing career started when she won an essay contest in Parents magazine.
  Fact 0.5: Berg's novels have sold in large numbers since her debut novel in 1993.
  Fact 0.6: Berg's novels have received several awards and nominations since her debut novel in 1993.
  Fact 0.7: Some critics have tagged Berg's novels as sentimental.
  Fact 0.8: Berg won the New England Book Awards in 1997.
Sentence 1: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 1.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 1.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 1.2: The Mississippi River flows entirely in the United States.
  Fact 1.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 1.4: The Mississippi River rises in northern Minnesota.
  Fact 1.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km).
  Fact 1.6: The Mississippi River flows to the Mississippi River Delta at the Gulf of Mexico.
  Fact 1.7: The Mississippi River has many tributaries.
  Fact 1.8: The Mississippi's watershed drains all or parts of 31 U.S. states.
  Fact 1.9: The Mississippi's watershed drains all or parts of 2 Canadian provinces.
  Fact 1.10: The Mississippi's watershed lies between the Rocky and Appalachian Mountains.
  Fact 1.11: The Mississippi ranks as the fourth-longest river in the world.
  Fact 1.12: The Mississippi ranks as the fifteenth-largest river in the world by discharge.
  Fact 1.13: The Mississippi River borders or passes through Minnesota.
  Fact 1.14: The Mississippi River borders or passes through Wisconsin.
  Fact 1.15: The Mississippi River borders or passes through Iowa.
  Fact 1.16: The Mississippi River borders or passes through Illinois.
  Fact 1.17: The Mississippi River borders or passes through Missouri.
  Fact 1.18: The Mississippi River borders or passes through Kentucky.
  Fact 1.19: The Mississippi River borders or passes through Tennessee.
  Fact 1.20: The Mississippi River borders or passes through Arkansas.
  Fact 1.21: The Mississippi River borders or passes through Mississippi.
  Fact 1.22: The Mississippi River borders or passes through Louisiana.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the Mississippi River's confluence with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul.
  Fact 2.3: Saint Paul is the state's capital.
  Fact 2.4: Minneapolis is abundantly rich in water.
  Fact 2.5: Minneapolis has 13 lakes.
  Fact 2.6: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.7: Many of Minneapolis's water features are connected by parkways in the Chain of Lakes.
  Fact 2.8: Many of Minneapolis's water features are connected by the Grand Rounds National Scenic Byway.
  Fact 2.9: Minneapolis was once the world's flour milling capital.
  Fact 2.10: Minneapolis was once a hub for timber.
  Fact 2.11: Minneapolis and its surrounding region are the primary business center between Chicago and Seattle.
  Fact 2.12: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.13: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.14: Minneapolis is an integral link to the global economy.
  Fact 2.15: Minneapolis is categorized as a global city.
Sentence 3: Newgate School is a post-secondary non-profit vocational-technical school for residents of Minneapolis and Saint Paul, Minnesota and the surrounding area. Newgate provides tuition-free automotive vocational training and technical career placement opportunities for low income adults. It offers professional automotive technical certification in three areas: Auto-body Repair, Auto mechanics and Detailing. Graduates are qualified to work as career apprentices in the auto services industry. Newgate’s practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings or for whom English is a second language. In 1981, Newgate pioneered the concept of using the sales of car donations as the single funding source for the school, thereby eliminating the dependence on tax-based government funding for support. Newgate began its Wheels for Women Program in 1996. Donated cars are repaired by the students and provided at no cost to single moms referred by social service agencies like the Jeremiah Program or Lutheran Social Services. Newgate provides approximately 50 cars per year through the Wheels program. In 2004, with bonds financed by the City of Minneapolis, the school constructed a new modern training facility and expanded its Auto Mechanics Training program.
  Fact 3.0: Newgate School is a post-secondary non-profit vocational-technical school.
  Fact 3.1: Newgate School serves residents of Minneapolis and Saint Paul, Minnesota and the surrounding area.
  Fact 3.2: Newgate provides tuition-free automotive vocational training for low income adults.
  Fact 3.3: Newgate provides technical career placement opportunities for low income adults.
  Fact 3.4: Newgate offers professional automotive technical certification in Auto-body Repair.
  Fact 3.5: Newgate offers professional automotive technical certification in Auto mechanics.
  Fact 3.6: Newgate offers professional automotive technical certification in Detailing.
  Fact 3.7: Graduates of Newgate are qualified to work as career apprentices in the auto services industry.
  Fact 3.8: Newgate's practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings.
  Fact 3.9: Newgate's practical, hands-on approach to teaching technical skills is highly successful with students for whom English is a second language.
  Fact 3.10: In 1981, Newgate pioneered using the sales of car donations as the single funding source for the school.
  Fact 3.11: Newgate's use of car donation sales as its single funding source eliminated dependence on tax-based government funding for support.
  Fact 3.12: Newgate began its Wheels for Women Program in 1996.
  Fact 3.13: Donated cars are repaired by Newgate students.
  Fact 3.14: Donated cars are provided at no cost to single moms.
  Fact 3.15: The single moms are referred by social service agencies like the Jeremiah Program.
  Fact 3.16: The single moms are referred by social service agencies like Lutheran Social Services.
  Fact 3.17: Newgate provides approximately 50 cars per year through the Wheels program.
  Fact 3.18: In 2004, Newgate constructed a new modern training facility with bonds financed by the City of Minneapolis.
  Fact 3.19: In 2004, Newgate expanded its Auto Mechanics Training program.

Retrieved items:
<item 1>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 1>

<item 2>
Gulf of Mexico
The Gulf of Mexico (Spanish: Golfo de México) is an ocean basin and a marginal sea of the Atlantic Ocean,  largely surrounded by the North American continent.
It is bounded on the northeast, north and northwest by the Gulf Coast of the United States, on the southwest and south by Mexico, and on the southeast by Cuba.
The U.S. states of Texas, Louisiana, Mississippi, Alabama, and Florida border the Gulf on the north, which are often referred to as the "Third Coast", in
comparison with the U.S. Atlantic and Pacific coasts.
</item 2>

<item 3>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 3>

<item 4>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 4>

<item 5>
Staaten River
The river rises of the western slopes of the Great Dividing Range approximately west of Cairns. The river flows generally northwest to the Staaten River
National Park and then west, joined by eleven minor tributaries before reaching its mouth and emptying into the Gulf of Carpentaria. From source to mouth the
river's waters overflow into intertwining lagoons that create an enormous wetland sanctuary for a vast array of unique wildlife and plants. When the rains of
the wet season cease, the Staaten River retreats from the floodplains and wetlands and becomes little more than a thread trickling down wide sand banks and a
string of important lagoon refuges. The river descends over its course.
</item 5>

<item 6>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 6>

<item 7>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 7>

<item 8>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 8>

<item 9>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 9>

<item 10>
Geography of the United States
The United States shares land borders with Canada (to the north) and Mexico (to the south), and a territorial water border with Russia in the northwest, and two
territorial water borders in the southeast between Florida and Cuba, and Florida and the Bahamas. The contiguous forty-eight states are otherwise bounded by the
Pacific Ocean on the west, the Atlantic Ocean on the east, and the Gulf of Mexico to the southeast. Alaska borders the Pacific Ocean to the south, the Bering
Strait to the west, and the Arctic Ocean to the north, while Hawaii lies far to the southwest of the mainland in the Pacific Ocean.
</item 10>
=== END ITEM id=e434bfcafaa37a59 ===

=== ITEM id=e9402e9f4c6e238d ===
Gold sentences and facts:
Sentence 0: The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
  Fact 0.0: The television industry developed in New York and is a significant employer in the city's economy.
  Fact 0.1: The three major American broadcast networks, ABC, CBS, and NBC, are all headquartered in New York.
  Fact 0.2: Many cable networks are based in New York City.
  Fact 0.3: Cable networks based in the city include MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central.
  Fact 0.4: The City of New York operates a public broadcast service, NYCTV.
  Fact 0.5: NYCTV has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
Sentence 1: Here and Now is an American television sitcom that aired on NBC from September 19, 1992 to January 2, 1993. The series starred Malcolm-Jamal Warner in the lead role, who prior to this series co-starred in "The Cosby Show" which ended its run in April 1992. Bill Cosby served as one of the show's executive producers along with Warner serving as executive consultant credited as M.J. Warner. The song "Tennessee" by Arrested Development was used as the show's theme song.
  Fact 1.0: Here and Now is an American television sitcom that aired on NBC from September 19, 1992 to January 2, 1993.
  Fact 1.1: Here and Now starred Malcolm-Jamal Warner in the lead role.
  Fact 1.2: Malcolm-Jamal Warner co-starred in "The Cosby Show" before this series.
  Fact 1.3: "The Cosby Show" ended its run in April 1992.
  Fact 1.4: Bill Cosby served as one of the executive producers of Here and Now.
  Fact 1.5: Warner served as executive consultant on Here and Now, credited as M.J. Warner.
  Fact 1.6: The song "Tennessee" by Arrested Development was used as the theme song of Here and Now.
Sentence 2: Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers. The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere on February 7, 2018 and conclude on February 25, 2018.
  Fact 2.0: Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin-off series of the American reality television series Big Brother.
  Fact 2.1: This season of Celebrity Big Brother will air during the winter of the 2017–18 network television season on CBS.
  Fact 2.2: This season will be the second U.S. Big Brother season to air outside the usual summer television season.
  Fact 2.3: The first U.S. Big Brother season to air outside the usual summer television season was Big Brother 9 in 2008.
  Fact 2.4: Julie Chen will return as host of Celebrity Big Brother.
  Fact 2.5: Allison Grodner and Rich Meehan will return as executive producers.
  Fact 2.6: The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America.
  Fact 2.7: CBS announced that Celebrity Big Brother is set to premiere on February 7, 2018.
  Fact 2.8: CBS announced that Celebrity Big Brother is set to conclude on February 25, 2018.

Retrieved items:
<item 1>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 1>

<item 2>
Bigg Boss
Bigg Boss is a Hindi (Bollywood) adaption of Big Brother created in Netherlands by John de Mol Jr., largely based on the Celebrity Big Brother model owned by
the Endemol Shine Group. The show was named Bigg Boss and a house was constructed for the purpose of the show at Lonavla in Maharashtra. Bigg Boss debuted on
television in 2006 through Sony Entertainment Television with Arshad Warsi as the host. The show gained popularity after Shilpa Shetty emerged as the winner in
Celebrity Big Brother 5 (UK) and replaced Warsi as the host in the second season of Bigg Boss. From the second season, the show has moved to Viacom 18's Colors.
</item 2>

<item 3>
Chris Bury
Christopher Robert "Chris" Bury (born December 10, 1953) is an American journalist at Al Jazeera America, where he is a correspondent for America Tonight. He is
best known for being a correspondent at ABC News "Nightline", where he also served as substitute anchor. Bury was also a national correspondent based in Chicago
for "World News with Diane Sawyer" and "Good Morning America".
</item 3>

<item 4>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 4>

<item 5>
Big Brother (American TV series)
The series currently has two spin - offs: Big Brother: Over The Top, which was the first reality game show to air exclusively on a streaming platform airing in
Fall 2016 on CBS's streaming service, CBS All Access; and Celebrity Big Brother, set to air on CBS in early 2018.
</item 5>

<item 6>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 6>

<item 7>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 7>

<item 8>
The Breakfast Club (radio show)
The Breakfast Club is an American syndicated radio show based in New York City hosted by DJ Envy, Angela Yee and Charlamagne tha God. It currently airs in 50
plus markets around the country and on REVOLT every morning. Common topics of discussion on the show are celebrity gossip (especially in the hip hop industry),
progressive politics, sexual and dating issues.
</item 8>

<item 9>
CNBC Tonight
CNBC Tonight is a weeknight business news programme broadcast live from 1800 - 2000 HK/SG/TWN time on CNBC Asia from 16 February 2005 to 16 December 2005. It
took the timeslot vacated by 3 former CNBC Asia programmes, "Business Center", "The Asian Wall Street Journal" and "e". The two-hour programme combined the mix
of Asian and global news headlines, corporate news and personal finance. It also featured upscale lifestyle features on travel, health, food and leisure. CNBC
Tonight was co-hosted by May Lee and Teymoor Nabili.
</item 9>

<item 10>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 10>
=== END ITEM id=e9402e9f4c6e238d ===

=== ITEM id=57fedd161cb2f253 ===
Gold sentences and facts:
Sentence 0: Cyberdyne Systems Series T-800 / T-850 Model 101, or "The Terminator", is a fictional character from the "Terminator" franchise portrayed by both Arnold Schwarzenegger and numerous actor stand-ins digitally overlaid with Schwarzenegger's likeness. The Terminator itself is part of a series of machines created by Skynet for infiltration-based assassination missions, and while an android for its appearance resembling a human, it is described as a cybernetic organism consisting of living tissue over a robotic endoskeleton.
  Fact 0.0: The Terminator is also known as Cyberdyne Systems Series T-800 / T-850 Model 101.
  Fact 0.1: The Terminator is a fictional character from the Terminator franchise.
  Fact 0.2: The Terminator is portrayed by Arnold Schwarzenegger.
  Fact 0.3: The Terminator is portrayed by numerous actor stand-ins digitally overlaid with Schwarzenegger's likeness.
  Fact 0.4: The Terminator is part of a series of machines created by Skynet.
  Fact 0.5: Skynet's machines are created for infiltration-based assassination missions.
  Fact 0.6: The Terminator is an android that resembles a human in appearance.
  Fact 0.7: The Terminator is described as a cybernetic organism.
  Fact 0.8: The Terminator consists of living tissue over a robotic endoskeleton.
Sentence 1: Several prominent Americans figure among Chretien du Bois' descendants, including former governor of Massachusetts William Floyd Weld, actor Marlon Brando, Jr., painter Mary Cassatt, journalist Maria Shriver (wife of California governor Arnold Schwarzenegger), Samuel Walton, General George Smith Patton III and film director George Lucas. W. E. B. Du Bois is also said to be a descendant.
  Fact 1.0: Several prominent Americans are among Chretien du Bois' descendants.
  Fact 1.1: William Floyd Weld is a former governor of Massachusetts and a descendant of Chretien du Bois.
  Fact 1.2: Marlon Brando, Jr. is an actor and a descendant of Chretien du Bois.
  Fact 1.3: Mary Cassatt is a painter and a descendant of Chretien du Bois.
  Fact 1.4: Maria Shriver is a journalist and a descendant of Chretien du Bois.
  Fact 1.5: Maria Shriver is the wife of California governor Arnold Schwarzenegger.
  Fact 1.6: Samuel Walton is a descendant of Chretien du Bois.
  Fact 1.7: General George Smith Patton III is a descendant of Chretien du Bois.
  Fact 1.8: George Lucas is a film director and a descendant of Chretien du Bois.
  Fact 1.9: W. E. B. Du Bois is said to be a descendant of Chretien du Bois.

Retrieved items:
<item 1>
Arnold Schwarzenegger
In 1968, Schwarzenegger and fellow bodybuilder Franco Columbu started a bricklaying business. The business flourished thanks to the pair's marketing savvy and
an increased demand following the 1971 San Fernando earthquake. Schwarzenegger and Columbu used profits from their bricklaying venture to start a mail order
business, selling bodybuilding and fitness-related equipment and instructional tapes.
</item 1>

<item 2>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 2>

<item 3>
Conan the Barbarian (1982 film)
Schwarzenegger performed most of his own stunts, and two types of swords, costing $10,000 each, were forged for his character. The editing process took over a
year and several violent scenes were cut.
</item 3>

<item 4>
Stig Olin
He was the father of actress Lena Olin and singer Mats Olin. He was married to film actresses Britta Holmberg and Helena Kallenbäck.
</item 4>

<item 5>
Edward Furlong
Edward Walter Furlong (born August 2, 1977) is an American actor and musician. Furlong won Saturn and MTV Movie Awards for his breakthrough performance as John
Connor in Terminator 2: Judgment Day (1991). The following year he gave an Independent Spirit Award - nominated turn opposite Jeff Bridges in American Heart,
and earned a second Saturn Award nomination for his work in Pet Sematary Two. He won a Young Artist Award for his performance alongside Kathy Bates in A Home of
Our Own (1993), and shared a further ensemble nomination with the cast of the film.
</item 5>

<item 6>
Arnold Schwarzenegger
Schwarzenegger became a naturalized U.S. citizen on September 17, 1983. Shortly before he gained his citizenship, he asked the Austrian authorities for the
right to keep his Austrian citizenship, as Austria does not usually allow dual citizenship. His request was granted, and he retained his Austrian citizenship.
In 2005, Peter Pilz, a member of the Austrian Parliament from the Austrian Green Party, demanded that Parliament revoke Schwarzenegger's Austrian citizenship
due to his decision not to prevent the executions of Donald Beardslee and Stanley Williams, causing damage of reputation to Austria, where the death penalty has
been abolished since 1968. This demand was based on Article 33 of the Austrian Citizenship Act that states: "A citizen, who is in the public service of a
foreign country, shall be deprived of his citizenship, if he heavily damages the reputation or the interests of the Austrian Republic." Pilz claimed that
Schwarzenegger's actions in support of the death penalty (prohibited in Austria under Protocol 13 of the European Convention on Human Rights) had indeed done
damage to Austria's reputation.
</item 6>

<item 7>
Melissa Reeves
Melissa Reeves Reeves (left) with Ty Treadway in 2010 Melissa Brennan (1967 - 03 - 14) March 14, 1967 (age 50) Eatontown, New Jersey, U.S. Other names Melissa
Brennan Missy Brennan Melissa B. Reeves Melissa Brennan Reeves Missy Reeves Occupation Actress Years active 1983 -- present Spouse (s) Scott Reeves (m. 1990)
Children
</item 7>

<item 8>
The 6th Day
The 6th Day is a 2000 American science fiction action film directed by Roger Spottiswoode and starring Arnold Schwarzenegger, Tony Goldwyn, Michael Rapaport and
Robert Duvall. In the film, a family man of the future is illegally cloned by accident as part of a vast conspiracy involving a shady billionaire businessman,
and is thrust into a struggle to clear his name and protect his family from the conspirators who seek to keep the cloning a secret. The title refers to the
Christian Genesis creation narrative, where God created mankind on the sixth day. The film was Terry Crews' acting debut.
</item 8>

<item 9>
Terminator (character)
Cyberdyne Systems Series T-800 / T-850 Model 101, or "The Terminator", is a fictional character from the "Terminator" franchise portrayed by both Arnold
Schwarzenegger and numerous actor stand-ins digitally overlaid with Schwarzenegger's likeness. The Terminator itself is part of a series of machines created by
Skynet for infiltration-based assassination missions, and while an android for its appearance resembling a human, it is described as a cybernetic organism
consisting of living tissue over a robotic endoskeleton.
</item 9>

<item 10>
John Connor
In The Terminator, John is mentioned and is the basis of the film. The Terminator (Arnold Schwarzenegger) is attempting to kill Sarah Connor (Linda Hamilton)
because she will be his mother, but does not make a physical appearance. However, at the end of the film, Sarah is shown to be pregnant with John.
</item 10>
=== END ITEM id=57fedd161cb2f253 ===
