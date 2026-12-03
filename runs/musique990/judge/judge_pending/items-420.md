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

=== ITEM id=ba06043e86e5205d ===
Gold sentences and facts:
Sentence 0: Cairo University is ranked as 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking) and 551-600 according to QS World University Rankings. American University in Cairo is ranked as 360 according to QS World University Rankings and Al-Azhar University, Alexandria University and Ain Shams University fall in the 701+ range. Egypt is currently opening new research institutes for the aim of modernising research in the nation, the most recent example of which is Zewail City of Science and Technology.
  Fact 0.0: Cairo University is ranked 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking).
  Fact 0.1: Cairo University is ranked 551-600 according to QS World University Rankings.
  Fact 0.2: American University in Cairo is ranked 360 according to QS World University Rankings.
  Fact 0.3: Al-Azhar University falls in the 701+ range.
  Fact 0.4: Alexandria University falls in the 701+ range.
  Fact 0.5: Ain Shams University falls in the 701+ range.
  Fact 0.6: Egypt is currently opening new research institutes to modernise research in the nation.
  Fact 0.7: The most recent example of Egypt's new research institutes is Zewail City of Science and Technology.
Sentence 1: At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School at the top of his class. He originally planned to continue his education in the United States, but then received an offer from the Conseil d’Etat to work as a legal advisor in the Ministry of Health.
  Fact 1.0: At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School.
  Fact 1.1: Ibrahim Shihata graduated at the top of his class.
  Fact 1.2: Ibrahim Shihata originally planned to continue his education in the United States.
  Fact 1.3: Ibrahim Shihata then received an offer from the Conseil d'Etat to work as a legal advisor in the Ministry of Health.

Retrieved items:
<item 1>
Isaac Ntiamoah
He was a member of the Australian 4 × 100 m relay team that equalled the Australian record when they qualified for the finals at the 2012 London Olympics. In
the final the team finished sixth. Ntiamoah also took a fourth place in the relay at the 2010 Commonwealth Games.
</item 1>

<item 2>
London
A number of world-leading education institutions are based in London. In the 2014/15 QS World University Rankings, Imperial College London is ranked joint 2nd
in the world (alongside The University of Cambridge), University College London (UCL) is ranked 5th, and King's College London (KCL) is ranked 16th. The London
School of Economics has been described as the world's leading social science institution for both teaching and research. The London Business School is
considered one of the world's leading business schools and in 2015 its MBA programme was ranked second best in the world by the Financial Times.
</item 2>

<item 3>
Switzerland
Switzerland has a stable, prosperous and high-tech economy and enjoys great wealth, being ranked as the wealthiest country in the world per capita in multiple
rankings. In 2011 it was ranked as the wealthiest country in the world in per capita terms (with "wealth" being defined to include both financial and
non-financial assets), while the 2013 Credit Suisse Global Wealth Report showed that Switzerland was the country with the highest average wealth per adult in
2013. It has the world's nineteenth largest economy by nominal GDP and the thirty-sixth largest by purchasing power parity. It is the twentieth largest
exporter, despite its small size. Switzerland has the highest European rating in the Index of Economic Freedom 2010, while also providing large coverage through
public services. The nominal per capita GDP is higher than those of the larger Western and Central European economies and Japan. If adjusted for purchasing
power parity, Switzerland ranks 8th in the world in terms of GDP per capita, according to the World Bank and IMF (ranked 15th according to the CIA
Worldfactbook).
</item 3>

<item 4>
Shiraz
Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of
Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from
Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed
through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing
trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus
fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has
a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
</item 4>

<item 5>
Somalis
Qur'anic schools (also known as dugsi) remain the basic system of traditional religious instruction in Somalia. They provide Islamic education for children,
thereby filling a clear religious and social role in the country. Known as the most stable local, non-formal system of education providing basic religious and
moral instruction, their strength rests on community support and their use of locally made and widely available teaching materials. The Qur'anic system, which
teaches the greatest number of students relative to other educational sub-sectors, is oftentimes the only system accessible to Somalis in nomadic as compared to
urban areas. A study from 1993 found, among other things, that "unlike in primary schools where gender disparity is enormous, around 40 per cent of Qur'anic
school pupils are girls; but the teaching staff have minimum or no qualification necessary to ensure intellectual development of children." To address these
concerns, the Somali government on its own part subsequently established the Ministry of Endowment and Islamic Affairs, under which Qur'anic education is now
regulated.
</item 5>

<item 6>
Brigham Young University
For 2016, U.S. News & World Report ranked BYU as tied for 66th for national universities in the United States. A 2013 Quarterly Journal of Economics study of
where the nation's top high school students choose to enroll ranked BYU No. 21 in its peer-reviewed study. The Princeton Review has ranked BYU the best value
for college in 2007, and its library is consistently ranked in the nation's top ten — No. 1 in 2004 and No. 4 in 2007. BYU is also ranked No. 19 in the U.S.
News and World Report's "Great Schools, Great Prices" lineup, and No. 12 in lowest student-incurred debt. Due in part to the school's emphasis on undergraduate
research, in rankings for 2008-2009, BYU was ranked No. 10 nationally for the number of students who go on to earn PhDs, No. 1 nationally for students who go on
to dental school, No. 6 nationally for students who go on to law school, and No. 10 nationally for students who go on to medical school.
</item 6>

<item 7>
James T. Schleifer
James Thomas Schleifer is an American historian, and emeritus Dean of the Mother Irene Gill Memorial Library, and professor at the College of New Rochelle.
</item 7>

<item 8>
Maquoketa Community High School
Maquoketa Community High School is a public high school in Maquoketa, Iowa, United States. It is located at 600 Washington, Maquoketa, Iowa.
</item 8>

<item 9>
Qualification types in the United Kingdom
RQF / CQFW level FHEQ level SCQF level EQF level Example qualification 8 8 12 8 Doctoral degree 7 7 11 7 Master's degree 6 6 10 6 Bachelor's degree with honours
9 Non-honours bachelor's degree 5 5 8 5 Higher National Diploma 7 Higher National Certificate N / A 6 A-level N / A 5 GCSE (grades A * -- C) N / A GCSE (grades
D-G) Entry E3 N / A Skills for Life E2 N / A N / A E1 N / A N / A
</item 9>

<item 10>
UC Davis School of Veterinary Medicine
The University of California, Davis, School of Veterinary Medicine is the largest veterinary school in the United States and is currently ranked #1 among
veterinary schools in the USA by US News & World report. In addition it is ranked 1st in the world according to the QS World University Rankings for two
consecutive years: 2015 and 2016. Established in 1948, the school is the primary health resource for California's various animal populations. It is located in
the southwest corner of the main campus of the University of California, Davis. The current Dean of Veterinary Medicine is Dr. Michael Lairmore.
</item 10>

<item 11>
Melbourne
Some of Australia's most prominent and well known schools are based in Melbourne. Of the top twenty high schools in Australia according to the Better Education
ranking, six are located in Melbourne. There has also been a rapid increase in the number of International students studying in the city. Furthermore, Melbourne
was ranked the world's fourth top university city in 2008 after London, Boston and Tokyo in a poll commissioned by the Royal Melbourne Institute of Technology.
Melbourne is the home of seven public universities: the University of Melbourne, Monash University, Royal Melbourne Institute of Technology (RMIT University),
Deakin University, La Trobe University, Swinburne University of Technology and Victoria University.
</item 11>

<item 12>
Switzerland
There are 12 universities in Switzerland, ten of which are maintained at cantonal level and usually offer a range of non-technical subjects. The first
university in Switzerland was founded in 1460 in Basel (with a faculty of medicine) and has a tradition of chemical and medical research in Switzerland. The
biggest university in Switzerland is the University of Zurich with nearly 25,000 students. The two institutes sponsored by the federal government are the ETHZ
in Zürich (founded 1855) and the EPFL in Lausanne (founded 1969 as such, formerly an institute associated with the University of Lausanne) which both have an
excellent international reputation.[note 10]
</item 12>

<item 13>
Programme for International Student Assessment
The Programme for International Student Assessment (PISA) is a worldwide study by the Organisation for Economic Co-operation and Development (OECD) in member
and non-member nations of 15 - year - old school pupils' scholastic performance on mathematics, science, and reading. It was first performed in 2000 and then
repeated every three years. Its aim is to provide comparable data with a view to enabling countries to improve their education policies and outcomes. It
measures problem solving and cognition in daily life.
</item 13>

<item 14>
FIFA World Rankings
The FIFA World Ranking is a ranking system for men's national teams in association football, currently led by Germany. The teams of the member nations of FIFA,
football's world governing body, are ranked based on their game results with the most successful teams being ranked highest. The rankings were introduced in
December 1992, and eight teams (Argentina, Belgium, Brazil, France, Germany, Italy, the Netherlands and Spain) have held the top position, of which Brazil have
spent longest ranked first.
</item 14>

<item 15>
Aurel Braun
Aurel Braun is Professor of International Relations and Political Science at the University of Toronto. He is also a senior member of the Centre for Eurasian,
Russian and East European Studies and of the Centre for International Studies, and a Fellow and Senator of Trinity College at the University of Toronto. Braun
has twice been appointed a Visiting Scholar at the Hoover Institution, Stanford University. Braun received his Ph.D. in international relations from the London
School of Economics (London, England). He is a Canadian citizen.
</item 15>

<item 16>
New Haven, Connecticut
New Haven's economy originally was based in manufacturing, but the postwar period brought rapid industrial decline; the entire Northeast was affected, and
medium-sized cities with large working-class populations, like New Haven, were hit particularly hard. Simultaneously, the growth and expansion of Yale
University further affected the economic shift. Today, over half (56%) of the city's economy is now made up of services, in particular education and health
care; Yale is the city's largest employer, followed by Yale – New Haven Hospital. Other large employers include St. Raphael Hospital, Smilow Cancer Hospital,
Southern Connecticut State University, Assa Abloy Manufacturing, the Knights of Columbus headquarters, Higher One, Alexion Pharmaceuticals, Covidien and United
Illuminating. Yale and Yale-New Haven are also among the largest employers in the state, and provide more $100,000+-salaried positions than any other employer
in Connecticut.[citation needed]
</item 16>

<item 17>
Akhter Husain
Akhter Husain was born on 1st August 1902 at Burhanpur (Central Province India) and received his early education from Hakimia High School, Burhanpur before
proceeding to MAO College at Aligarh (which later became Aligarh Muslim University), graduating later from Allahbad University. He was selected for the
prestigious Indian Civil Service in 1924 and completed his education and training at St. John's College, Cambridge, England. Upon return from England, he was
posted to serve in the province of Punjab in 1926. He served in various administrative positions in different districts of the province, before being appointed
as Under Secretary in the Government of India in 1930. He returned to Provincial administration in 1936. Akhter Husain received a British government award of
Order of the British Empire (OBE) on 1 January 1944 for his groundbreaking work of settlement in the district of Gurgaon in Punjab in 1943. He was appointed
Chief Secretary in the undivided Punjab in 1946, a position he occupied during the partition of British India.
</item 17>

<item 18>
Islam by country
About 15% of Muslims reside in Sub-Saharan Africa, and sizeable Muslim communities are also found in the Americas, China, Russia, and Europe.Western Europe
hosts many Muslim immigrant communities where Islam is the second-largest religion after Christianity, where it represents 6% of the total population or 24
million people. Converts and immigrant communities are found in almost every part of the world.
</item 18>

<item 19>
Robert Khayat
Robert Conrad "Bob" Khayat (born April 18, 1938) was the 15th Chancellor of the University of Mississippi. He was appointed in 1995. Khayat, a former student of
the University of Mississippi, is the only Chancellor of the university to be a member of the Student Hall of Fame there. He has B.A. and J.D. degrees from the
University of Mississippi and a LL.M. degree from Yale University.
</item 19>

<item 20>
Hatef Esfahani
Hatef Esfahani was born in Isfahan (Esfahan), a central province of Iran, and most likely he died there in 1783. (Some documents also indicate that he died in
1777). Hatef's date of birth is unknown. He was contemporary to at least seven rulers of Iran, namely Shah Rukh of Persia (ruled 1748–1796), Karim Khan Zand (r.
1760–1779), Abolfath Khan, Mohammad Ali Khan, Sadiq Khan Zand, and Ali Murad Khan (all from Zand dynasty who ruled 1779–1785), and Agha Mohammad Khan, the
founder of Qajar dynasty (r. 1781–1797). He studied mathematics, medicine, philosophy, literature, and foreign languages (Turkish and Arabic). He had a son and
a daughter. His daughter, named Beygom, married poet Mirza Ali Akbar Naziri.
</item 20>

<item 21>
An-Nekhel Fortress
The Fortress of an-Nekhel is a Ksar (castle) located in the Nekhel Municipality of the Sinai Peninsula in Egypt. It holds a strategic location at the exact
center of the peninsula. Excavations at the site have revealed remains dating from Ancient Egypt. It has historically been an important stop and staging ground
for Muslim pilgrims undertaking the Hajj or Umra, holy Muslim pilgrimages.
</item 21>

<item 22>
Yu Lihua
Yu Lihua was born in Shanghai and went to university in Taiwan, taking history at National Taiwan University. Then she went to the United States to do a
graduate degree in journalism at UCLA and then to teach Chinese literature in the Department of Comparative University at the State University of New York.
</item 22>

<item 23>
Leslie Kirwan
Leslie A. Kirwan is an American government official and college administrator who currently serves as the Faculty of Arts and Sciences Dean for Administration
and Finance at Harvard University.
</item 23>

<item 24>
Houston
In 2008, Houston received top ranking on Kiplinger's Personal Finance Best Cities of 2008 list, which ranks cities on their local economy, employment
opportunities, reasonable living costs, and quality of life. The city ranked fourth for highest increase in the local technological innovation over the
preceding 15 years, according to Forbes magazine. In the same year, the city ranked second on the annual Fortune 500 list of company headquarters, first for
Forbes magazine's Best Cities for College Graduates, and first on their list of Best Cities to Buy a Home. In 2010, the city was rated the best city for
shopping, according to Forbes.
</item 24>

<item 25>
University of Miami
University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years
ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost
Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S.
Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis
Website www.miami.edu
</item 25>

<item 26>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 26>

<item 27>
Steven Lamy
Steven Lamy is a professor of international relations and a Vice Dean for the USC Dana and David Dornsife College of Letters, Arts and Sciences at the
University of Southern California. He is also a past Director of the University of Southern California School of International Relations.
</item 27>

<item 28>
Jason Hu
Hu attended, then known as Big Tiger. He had relatively low friends, but that didn't matter. All that Jason Hu cared about was success. After graduating from
Taichung Municipal First High School, then known as Chu-jen (居仁, Hanyu Pinyin: Juren) High School, Jason Hu attended National Chengchi University where he
studied in the Diplomatic Studies Department, graduating in 1970. He attended the University of South Carolina from 1971–73 and pursued a master's degree in
international studies but had to withdraw due to his father's ailing health. He later studied in the United Kingdom, first to the University of Southampton,
where he studied International Relations, then to Balliol College, University of Oxford, where he received his PhD in International Relations in 1984.
</item 28>

<item 29>
A. Carl Helmholz
Helmholz was born in Evanston, Illinois on May 24, 1915. He attended the Shattuck School military academy in Faribault, Minnesota, following which he went to
Harvard University for his undergraduate education. In 1936, Helmholz won a fellowship to study at the Cambridge University for one year. On the advice of his
family neighbour and future Nobel laureate Luis Alvarez, Helmolz moved to the University of California, Berkeley for his graduate education.
</item 29>

<item 30>
Eton College
Not all boys who pass the College election examination choose to become King's Scholars. If they choose instead to belong to one of the 24 Oppidan Houses, they
are known as Oppidan Scholars. Oppidan scholarships may also be awarded for consistently performing with distinction in School and external examinations. To
gain an Oppidan Scholarship, a boy must have either three distinctions in a row or four throughout his career. Within the school, an Oppidan Scholar is entitled
to use the letters OS after his name.
</item 30>

<item 31>
Washington University in St. Louis
In the 2015 US News & World Report America's Best Graduate Schools, the law school is ranked 18th nationally, out of over 180 law schools. In particular, its
Clinical Education Program is currently ranked 4th in the nation. This year, the median score placed the average student in the 96th percentile of test takers.
The law school offers a full-time day program, beginning in August, for the J.D. degree. The law school is located in a state-of-the-art building,
Anheuser-Busch Hall (opened in 1997). The building combines traditional architecture, a five-story open-stacks library, an integration of indoor and outdoor
spaces, and the latest wireless and other technologies. National Jurist ranked Washington University 4th among the "25 Most Wired Law Schools."
</item 31>

<item 32>
Okinawa Institute of Science and Technology
The is an interdisciplinary graduate school located in Onna, Okinawa Prefecture, Japan. The school offers a 5-year PhD program in Science. Over half of the
faculty and students are recruited from outside Japan, and all education and research is conducted entirely in English.
</item 32>

<item 33>
Abu Bakr Atiku
Abu Bakr Atiku dan Shehu was born to the second wife of Usman dan Fodio in 1782. He was involved, as were all his siblings, in studies directed by his father in
Degel until the family and some followers were exiled in 1804. Like his brother Muhammed Bello and his sister Nana Asma’u, he dedicated significant part of his
early years to study and wrote poetry, history, and on Islamic studies. Many of his works of history and poetry survive and are considered key texts of the era.
</item 33>

<item 34>
University of Kansas
In the U.S. News & World Report's "America’s Best Colleges" 2016 issue, KU’s School of Engineering was ranked tied for 90th among national universities.
</item 34>

<item 35>
Nanjing
Nanjing has been the educational centre in southern China for more than 1700 years. There are 75 institutions of higher learning till 2013. The number of
National key laboratories, National key disciplines and the academicians of Chinese Academy of Sciences and Chinese Academy of Engineering all rank third in the
nation. It boasts some of the most prominent educational institutions in the region, some of which are listed as follows:
</item 35>

<item 36>
Southampton
The University of Southampton, which was founded in 1862 and received its Royal Charter as a university in 1952, has over 22,000 students. The university is
ranked in the top 100 research universities in the world in the Academic Ranking of World Universities 2010. In 2010, the THES - QS World University Rankings
positioned the University of Southampton in the top 80 universities in the world. The university considers itself one of the top 5 research universities in the
UK. The university has a global reputation for research into engineering sciences, oceanography, chemistry, cancer sciences, sound and vibration research,
computer science and electronics, optoelectronics and textile conservation at the Textile Conservation Centre (which is due to close in October 2009.) It is
also home to the National Oceanography Centre, Southampton (NOCS), the focus of Natural Environment Research Council-funded marine research.
</item 36>

<item 37>
Hochschule für die Wissenschaft des Judentums
Hochschule für die Wissenschaft des Judentums, or Higher Institute for Jewish Studies, was a rabbinical seminary, established in Berlin in 1872 and closed down
by the Nazi government of Germany in 1942. Upon the order of the government, the name was officially changed (1883–1923 and 1933–42) to Lehranstalt für die
Wissenschaft des Judentums.
</item 37>

<item 38>
Shaker Mahmoud
Shaker Mahmoud Hamza (born 5 May 1960) is an Iraqi football midfielder who played for Iraq in the 1986 FIFA World Cup. He also played for Al-Shabab.
</item 38>

<item 39>
Will Smith
Smith was born on September 25, 1968 in Philadelphia, Pennsylvania, to Caroline (Bright), a Philadelphia school board administrator, and Willard Carroll Smith
Sr., a U.S. Air Force veteran and refrigeration engineer. He grew up in West Philadelphia's Wynnefield neighborhood, and was raised Baptist. He has an elder
sister named Pamela and two younger siblings, twins Harry and Ellen. Smith attended Our Lady of Lourdes, a private Catholic elementary school in Philadelphia.
His parents separated when he was 13, but did not actually divorce until around 2000.Smith attended Overbrook High School. While it has been widely reported
that Smith turned down a scholarship to attend the Massachusetts Institute of Technology (MIT), he never applied to college because he "wanted to rap." Smith
says he was admitted to a "pre-engineering [summer] program" at MIT for high school students, but he did not attend. According to Smith, "My mother, who worked
for the School Board of Philadelphia, had a friend who was the admissions officer at MIT. I had pretty high SAT scores and they needed black kids, so I probably
could have gotten in. But I had no intention of going to college."
</item 39>

<item 40>
Florida International University College of Law
The 2017 U.S. News & World Report's ``Best Law School Rankings ''ranked the FIU College of Law at 100 in the United States. This represents an increase of more
than 51 spots since 2009.
</item 40>

<item 41>
Jill Bauman
Jill Bauman got her Bachelor of Arts from Adelphi University. She did her Graduate work at Adelphi University and Queens College. She is a Life Member of the
Art Students League of New York.
</item 41>

<item 42>
Frankfurt
Frankfurt hosts two universities and several specialist schools. The two business schools are Goethe University Frankfurt's Goethe Business School and Frankfurt
School of Finance & Management.
</item 42>

<item 43>
BBC African Footballer of the Year
BBC African Footballer of the Year Presented by BBC World Service First awarded 1992 Currently held by Mohamed Salah Television / radio coverage Network BBC
</item 43>

<item 44>
Brigham Young University
10 nationally for students who go on to medical school. BYU is designated as a research university with high research activity by the Carnegie Foundation for
the Advancement of Teaching.]] Forbes Magazine ranked it as the No. 1 "Top University to Work For in 2014" and as the best college in Utah.
</item 44>

<item 45>
Ben Shuldiner
Shuldiner (b. April 19, 1977) was raised in New York, though his family moved considerably when he was a child due to his father Joseph Shuldiner's involvement
in the movement to improve public housing (Joseph Shuldiner eventually became an undersecretary of housing in the Clinton Administration). When Ben Shuldiner
attended Harvard University as an undergraduate, he became involved in labor activism and was selected to join the inaugural class of the AFL-CIO’s Union
Summer, where he worked organizing day care workers in urban Chicago. On campus, he co-founded Harvard’s Progressive Student Labor Movement to fight for living
wages for university employees and also served as a sports writer for The Harvard Crimson. In addition to his primary study of History of Science, he took
graduate-level education courses to earn his teaching credentials and graduated Magna Cum Laude in 1999.
</item 45>

<item 46>
Soonchunhyang University
Soonchunhyang University (SCH) is a private university in South Korea, founded in 1978. It is located in the city of Asan, South Chungcheong province, about 52
miles (88 km) southwest of Seoul. It was founded by Dr. Succ-Jo Suh in 1978 as a medical college with 80 students, but expanded to become a comprehensive
university in 1980, offering both undergraduate and graduate programs. In 2009, the university was ranked 31st among all South Korean universities in a
comprehensive evaluation by the JoongAng Ilbo. It was also ranked 151st among Asia-Pacific universities by Chosun-QS Asia in 2010.
</item 46>

<item 47>
Boğaziçi University
Boğaziçi University (also known as Bosphorus University, , "Boğaziçi" literally meaning Bosphorus in Turkish) is a major research university located on the
European side of the Bosphorus strait in Istanbul, Turkey. It has four faculties and two schools offering undergraduate degrees, and six institutes offering
graduate degrees. The language of instruction is English.
</item 47>

<item 48>
Medical College of Georgia
The Medical College of Georgia (often referred to as MCG) is the flagship medical school of the University System of Georgia, the state's only public medical
school, and one of the top 10 largest medical schools in the United States. Established in 1828 as the Medical Academy of Georgia, MCG is the oldest and
founding school of Augusta University. It is the third - oldest medical school in the Southeast and the 13th oldest in the nation. With 22 departments, it
offers both a Doctor of Medicine (MD) as well as MD - PhD, MD - MPH, and MD - MBA degrees. Its ranking in research is # 83, and its ranking in primary care is
Not Published.
</item 48>

<item 49>
Islamia College University
At the foundation stone laying ceremony, Sir Roos Keppel and other British officials were present, so Haji Sahib hid his face in his sheet (Chadar) from them
and was led by Sheikh Muhammad Ibrahim to the place where he was to lay the foundation stone. After laying the stone Haji Sahib went to Tehkal and then returned
to the tribal territory.
</item 49>

<item 50>
Washington University in St. Louis
Washington University School of Law offers joint-degree programs with the Olin Business School, the Graduate School of Arts and Sciences, the School of
Medicine, and the School of Social Work. It also offers an LLM in Intellectual Property and Technology Law, an LLM in Taxation, an LLM in US Law for Foreign
Lawyers, a Master of Juridical Studies (MJS), and a Juris Scientiae Doctoris (JSD). The law school offers 3 semesters of courses in the Spring, Summer, and
Fall, and requires at least 85 hours of coursework for the JD.
</item 50>

<item 51>
Khaled Al Zakiba
Khaled Al Zakiba is Qatari footballer who is a defender for Muaither . He is a member of the Qatar national football team.
</item 51>

<item 52>
Portugal
The Bologna process has been adopted, since 2006, by Portuguese universities and poly-technical institutes. Higher education in state-run educational
establishments is provided on a competitive basis, a system of numerus clausus is enforced through a national database on student admissions. However, every
higher education institution offers also a number of additional vacant places through other extraordinary admission processes for sportsmen, mature applicants
(over 23 years old), international students, foreign students from the Lusosphere, degree owners from other institutions, students from other institutions
(academic transfer), former students (readmission), and course change, which are subject to specific standards and regulations set by each institution or course
department. Most student costs are supported with public money. However, with the increasing tuition fees a student has to pay to attend a Portuguese state-run
higher education institution and the attraction of new types of students (many as part-time students or in evening classes) like employees, businessmen,
parents, and pensioners, many departments make a substantial profit from every additional student enrolled in courses, with benefits for the college or
university's gross tuition revenue and without loss of educational quality (teacher per student, computer per student, classroom size per student, etc.).
</item 52>

<item 53>
Indian River Charter High School
Founded in 1998, Indian River Charter High School enrolls 750 students in grades 9 through 12. Located next door to Indian River State College’s Mueller Campus,
students are encouraged to participate in dual enrollment. IRCHS has regularly rated an “A” or “B” school by Florida’s School Rating System and has been the
highest rated high school in Indian River County for the past ten years. Students shoulder a great deal of responsibility within the school environment, from
the open campus, to Homebase expectations, and participation in community projects such as cultural events, government meetings, and volunteer activities. Each
student is expected to follow a seven point behavior contract in order to remain a student at IRCHS. All students, staff and board members are required to
submit to random drug testing in order to remain in the school.
</item 53>

<item 54>
Zhu Qinan
Zhu Qinan (; born November 15, 1984 in Wenzhou, Zhejiang) is a male Chinese sport shooter. He won the gold medal at the 2004 Athens Olympics in the Men's 10 m
Air Rifle event and a silver medal at the 2008 Beijing Olympics in the Men's 10 m Air Rifle event. Zhu currently is studying at Zhejiang University.
</item 54>

<item 55>
Institute of technology
There are 16 autonomous Indian Institutes of Technology in addition to 30 National Institutes of Technology which are Government Institutions. In addition to
these there are many other Universities which offer higher technical courses. The Authority over technical education in India is the AICTE.
</item 55>

<item 56>
Armenia
Foreign students' department for Armenian diaspora established in 1957 later was enlarged and the enrollment of foreign students began. Nowadays the YSMU is a
Medical Institution corresponding to international requirements, trains medical staff for not only Armenia and neighbor countries, i.e. Iran, Syria, Lebanon,
Georgia, but also many other leading countries all over the world. A great number of foreign students from India, Nepal, Sri Lanka, the USA and Russian
Federation study together with Armenian students. Nowadays the university is ranked among famous higher Medical Institutions and takes its honorable place in
the World Directory of Medical Schools published by the WHO.
</item 56>

<item 57>
Institute of technology
University of Engineering & Technology or University of Engineering Sciences are the recognized universities that grant Bachelor's and master's degrees in
undergraduate and graduate studies respectively. The Bachelor of Science degree awarded by Universities of Engineering & Technology or University of Engineering
Sciences are 4 years full-time program after finishing 13 years of education (international high school certificate) in Pakistan known as F.Sc equivalent to
British system A-Level.
</item 57>

<item 58>
University of Kansas
The city management and urban policy program was ranked first in the nation, and the special education program second, by U.S. News & World Report's 2016
rankings. USN&WR also ranked several programs in the top 25 among U.S. universities.
</item 58>

<item 59>
Sophia Batchelor
Sophia Batchelor (born 20 April 1995 in Canterbury, New Zealand) is a swimmer from New Zealand who competed at the 2013 World Aquatics Championships. In 2013,
she enrolled at the University of California, Berkeley, but has since enrolled at the University of Florida.
</item 59>

<item 60>
Al-Ameen College of Pharmacy
Al-Ameen College of Pharmacy Established under the aegis of the Al-Ameen Educational Society in 1983. Al-Ameen Educational Society is one of the biggest
minority education society in India established in the year 1966. Dr.Mumtaz Ahmed Khan is the founder of the Society. It was started to meet the needs of
education in the city and of minority Muslim community.
</item 60>

<item 61>
Imperial College London
In 1988 Imperial merged with St Mary's Hospital Medical School, becoming The Imperial College of Science, Technology and Medicine. In 1995 Imperial launched its
own academic publishing house, Imperial College Press, in partnership with World Scientific. Imperial merged with the National Heart and Lung Institute in 1995
and the Charing Cross and Westminster Medical School, Royal Postgraduate Medical School (RPMS) and the Institute of Obstetrics and Gynaecology in 1997. In the
same year the Imperial College School of Medicine was formally established and all of the property of Charing Cross and Westminster Medical School, the National
Heart and Lung Institute and the Royal Postgraduate Medical School were transferred to Imperial as the result of the Imperial College Act 1997. In 1998 the Sir
Alexander Fleming Building was opened by Queen Elizabeth II to provide a headquarters for the College's medical and biomedical research.
</item 61>

<item 62>
Reda Shehata
Reda Shehata (born January 24, 1981 in Egypt) is an Egyptian football midfielder. He is a member of the Egypt national football team.
</item 62>

<item 63>
London
London is home to five major medical schools – Barts and The London School of Medicine and Dentistry (part of Queen Mary), King's College London School of
Medicine (the largest medical school in Europe), Imperial College School of Medicine, UCL Medical School and St George's, University of London – and has a large
number of affiliated teaching hospitals. It is also a major centre for biomedical research, and three of the UK's five academic health science centres are based
in the city – Imperial College Healthcare, King's Health Partners and UCL Partners (the largest such centre in Europe).
</item 63>

<item 64>
Brigham Young University
Using 2010 fiscal year data, the Association of University Technology Managers ranked BYU No. 3 in an evaluation of universities creating the most startup
companies through campus research.
</item 64>

<item 65>
Prisdang
Prince Prisdang was born in Bangkok, as Prince Prisdang Chumsai, a grandson of Rama III. He was educated in Singapore and in England, subsequently graduated
with all the top awards from King's College London in 1876. The event was reported in "The Times" of London on 7 July that year.
</item 65>

<item 66>
Affirmative action in the United States
To accommodate the ruling in Hopwood v. Texas banning any use of race in school admissions, the State of Texas passed a law guaranteeing entry to any state
university if a student finished in the top 10% of their graduating class. Florida and California have also replaced racial quotas with class rank and other
criteria. Class rank tends to benefit top students at less competitive high schools, to the detriment of students at more competitive high schools. This effect,
however, may be intentional since less-funded, less competitive schools are more likely to be schools where minority enrollment is high. Critics argue that
class rank is more a measure of one's peers than of one's self. The top 10% rule adds racial diversity only because schools are still highly racially segregated
because of residential patterns. The class rank rule has the same consequence as traditional affirmative action: opening schools to students who would otherwise
not be admitted had the given school used a holistic, merit-based approach. From 1996 to 1998, Texas had merit-based admission to its state universities, and
minority enrollment dropped. The state's adoption of the "top 10 percent" rule returned minority enrollment to pre-1996 levels.
</item 66>

<item 67>
Muslim world
Other influential Muslim philosophers include al-Jahiz, a pioneer in evolutionary thought; Ibn al-Haytham (Alhazen), a pioneer of phenomenology and the
philosophy of science and a critic of Aristotelian natural philosophy and Aristotle's concept of place (topos); Al-Biruni, a critic of Aristotelian natural
philosophy; Ibn Tufail and Ibn al-Nafis, pioneers of the philosophical novel; Shahab al-Din Suhrawardi, founder of Illuminationist philosophy; Fakhr al-Din
al-Razi, a critic of Aristotelian logic and a pioneer of inductive logic; and Ibn Khaldun, a pioneer in the philosophy of history.
</item 67>

<item 68>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 68>

<item 69>
Washington University in St. Louis
In 2013, Washington University received a record 30,117 applications for a freshman class of 1,500 with an acceptance rate of 13.7%. More than 90% of incoming
freshmen whose high schools ranked were ranked in the top 10% of their high school classes. In 2006, the university ranked fourth overall and second among
private universities in the number of enrolled National Merit Scholar freshmen, according to the National Merit Scholar Corporation's annual report. In 2008,
Washington University was ranked #1 for quality of life according to The Princeton Review, among other top rankings. In addition, the Olin Business School's
undergraduate program is among the top 4 in the country. The Olin Business School's undergraduate program is also among the country's most competitive,
admitting only 14% of applicants in 2007 and ranking #1 in SAT scores with an average composite of 1492 M+CR according to BusinessWeek.
</item 69>

<item 70>
Helmut Schmidt University
The Helmut Schmidt University (), located in Hamburg, Germany, is a German military educational establishment that was founded in 1973 at the initiative of the
then-Federal Minister of Defence, Helmut Schmidt. Originally known as the "University of the Bundeswehr Hamburg" ("Universität der Bundeswehr"), its complete
official name today is "Helmut-Schmidt-Universität/Universität der Bundeswehr Hamburg". Teaching first started in Autumn of 1973. It is one of two universities
that were established by the Bundeswehr to train and educate its future and existing officers.
</item 70>

<item 71>
Graham Higman
Higman was born in Louth, Lincolnshire and attended Sutton High School, Plymouth, winning a scholarship to Balliol College, Oxford. In 1939 he co-founded The
Invariant Society, the student mathematics society, and earned his DPhil from the University of Oxford in 1941. His thesis, "The units of group-rings", was
written under the direction of J. H. C. Whitehead.
</item 71>

<item 72>
Ribal al-Assad
Ribal al-Assad was born in Damascus, the 13th of 16 siblings. He is the son of Rifaat al-Assad and his third wife Line Al-Khayer, sister in law of the late
Saudi king Abdullah bin Abdulaziz, and is thus a member of the al-Assad family. His father, Rifaat al-Assad, a younger brother of the late President Hafez
Al-Assad, was a powerful security chief and commander of the Defense Companies, who was responsible for the 1982 Hama massacre. After attempting a coup d'état,
he and his family went into exile in France, then the UK. Ribal, at the age of 9, and his family then moved to Paris, where he continued to live until the age
of 16. At the age of 16, Ribal al-Assad began High School in New York and Houston, before attending university in Boston.
</item 72>

<item 73>
Naji Shushan
Naji Shushan (; born January 14, 1981 in Tripoli, Libya) is a Libyan football defender currently playing for Alahly. He was a member of the Libya national
football team.
</item 73>

<item 74>
Imperial College London
The Royal School of Mines was established by Sir Henry de la Beche in 1851, developing from the Museum of Economic Geology, a collection of minerals, maps and
mining equipment. He created a school which laid the foundations for the teaching of science in the country, and which has its legacy today at Imperial. Prince
Albert was a patron and supporter of the later developments in science teaching, which led to the Royal College of Chemistry becoming part of the Royal School
of Mines, to the creation of the Royal College of Science and eventually to these institutions becoming part of his plan for South Kensington being an
educational region.
</item 74>

<item 75>
Switzerland
Switzerland is one of the richest and wealthiest countries in the world. Switzerland ranks top or close to the top in several metrics of national performance,
including government transparency, civil liberties, quality of life, economic competitiveness, and human development. It has the highest nominal wealth
(financial and non-financial assets) per adult in the world according to Credit Suisse and the eighth-highest per capita gross domestic product on the IMF list.
Zürich and Geneva have each been ranked among the top cities with the highest quality of life in the world, with the former ranked 2nd globally, according to
Mercer.
</item 75>

<item 76>
Zubarah
Zubarah (), also referred to as Al Zubarah or Az Zubarah, is a ruined and ancient fort located on the north western coast of the Qatar peninsula in the Al
Shamal municipality, about 105 km from the Qatari capital of Doha. It was founded by Shaikh Muhammed bin Khalifa, the founder father of Al Khalifa royal family
of Bahrain, the main and principal Utub tribe in the first half of the eighteenth century. It was designated a UNESCO World Heritage Site in 2013.
</item 76>

<item 77>
Sa-Hali Secondary School
Sa-Hali Secondary School is a public high school in Kamloops, British Columbia, Canada. It is a part of School District 73 Kamloops/Thompson. Sa-Hali serves
grades 8-12 and it operates on a two semester system.
</item 77>

<item 78>
Egypt
Cairo University is ranked as 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking) and 551-600 according to QS World University
Rankings. American University in Cairo is ranked as 360 according to QS World University Rankings and Al-Azhar University, Alexandria University and Ain Shams
University fall in the 701+ range. Egypt is currently opening new research institutes for the aim of modernising research in the nation, the most recent example
of which is Zewail City of Science and Technology.
</item 78>

<item 79>
Zulfadhli Mohamed
Zulfadhli Bin Mohamed (born 12 April 1992) is a Malaysian footballer who plays as a goalkeeper for Malaysian club MISC-MIFA.
</item 79>

<item 80>
Paul Koulibaly
Keba Paul Koulibaly is a Burkinabé football defender who plays for the Burkina Faso national football team. He plays as a centre back or a left back. He
currently plays for ENPPI Club in Egypt.
</item 80>

<item 81>
Eugene Paul Nassar
Nassar was founder and former Director of the Ethnic Heritage Studies Center at Utica College. His Papers, which include many items—such as notices and reviews
of his work— are housed in the Archives of Utica College.
</item 81>

<item 82>
Ali
While Sunnis consider Ali the fourth and final of the Rashidun (rightly guided) caliphs, Shia Muslims regard Ali as the first Imam after Muhammad due to their
interpretation of the events at Ghadir Khumm. Shia Muslims also believe that Ali and the other Shia Imams (all of whom are from the Ahl al-Bayt, Muhammad's
household) are the rightful successors to Muhammad. Ali has also received recognition from a variety of non-Muslim organizations, such as the United Nations and
the World Organization for Human Rights, for his governance and social justice.
</item 82>

<item 83>
Khair Bakhsh Marri
Khair Bakhsh Marri had received his early education in Kohlu and higher education from Aitchison College, Lahore. Khair Bakhsh Marri had six sons — Balach
Marri, Changez Marri, Hyrbyair Marri, Ghazan Marri, Hamza Marri and Mehran Marri.
</item 83>

<item 84>
Pelham High School (Georgia)
Pelham High School is a public high school located in Pelham, Georgia, United States. The school serves grades 9-12 in the Pelham City School District.
</item 84>

<item 85>
Abraham Lavender
Abraham D. Lavender (born 1940) is a professor of Sociology at Florida International University in Miami, Florida, where his special areas of interest include
ethnic relations, Judaica, political sociology, urban sociology, the sociology of sexuality, and social deviance. He is Editor in Chief of the 'Journal of
Spanish, Portuguese, and Italian Crypto Jews', and is past president of the Society for Crypto-Judaic Studies. He has previously been a professor of sociology
at St. Mary's College in Maryland, and at the University of Miami. He has taught at FIU since 1990.
</item 85>

<item 86>
Harvard University
Harvard has been highly ranked by many university rankings. In particular, it has consistently topped the Academic Ranking of World Universities (ARWU) since
2003, and the THE World Reputation Rankings since 2011, when the first time such league tables were published. When the QS and Times were published in
partnership as the THE-QS World University Rankings during 2004-2009, Harvard had also been regarded the first in every year. The University's undergraduate
program has been continuously among the top two in the U.S. News & World Report. In 2014, Harvard topped the University Ranking by Academic Performance (URAP).
It was ranked 8th on the 2013-2014 PayScale College Salary Report and 14th on the 2013 PayScale College Education Value Rankings. From a poll done by The
Princeton Review, Harvard is the second most commonly named "dream college", both for students and parents in 2013, and was the first nominated by parents in
2009. In 2011, the Mines ParisTech : Professional Ranking World Universities ranked Harvard 1st university in the world in terms of number of alumni holding CEO
position in Fortune Global 500 companies.
</item 86>

<item 87>
Islamia College University
Haji Sahib of Turangzai, the most famous Pukhtun religious leader of the time was requested by Nawab Sir Sahibzada Abdul Qayyum to lay the foundation stone of
Islamia College. Haji Sahib agreed to the request, however, he had been declared a proclaimed offender by the British for his anti-British activities and his
entry was banned into British controlled territory. He was residing in tribal territory, which was outside British control, so Nawab Sahib prevailed upon Sir
George Roos - Keppel and the British to permit Haji Sahib to enter British controlled territory for one day so he could lay the foundation stone of Islamia
College. The British agreed to this request with the understanding that Haji Sahib would return to tribal territory once he had laid the foundation stone. Haji
Sahib was permitted to enter British controlled territory for the ceremony and spent the night in the 'Pokh' Mosque of Tehkal.
</item 87>

<item 88>
Brigham Young University
In 2009, the university's Marriott School of Management received a No. 5 ranking by BusinessWeek for its undergraduate programs, and its MBA program was ranked
by several sources: No. 22 ranking by BusinessWeek, No. 16 by Forbes, and No. 29 by U.S. News & World Report. Among regional schools the MBA program was ranked
No. 1 by The Wall Street Journal's most recent ranking (2007), and it was ranked No. 92 among business schools worldwide in 2009 by Financial Times. For 2009,
the university's School of Accountancy, which is housed within the Marriott School, received two No. 3 rankings for its undergraduate program—one by Public
Accounting Report and the other by U.S. News & World Report. The same two reporting agencies also ranked the school's MAcc program No. 3 and No. 8 in the
nation, respectively. In 2010, an article in the Wall Street Journal listing institutions whose graduates were the top-rated by recruiters ranked BYU No. 11.
Using 2010 fiscal year data, the Association of University Technology Managers ranked BYU No.
</item 88>

<item 89>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 89>

<item 90>
Egypt
The Pew Forum on Religion & Public Life ranks Egypt as the fifth worst country in the world for religious freedom. The United States Commission on International
Religious Freedom, a bipartisan independent agency of the US government, has placed Egypt on its watch list of countries that require close monitoring due to
the nature and extent of violations of religious freedom engaged in or tolerated by the government. According to a 2010 Pew Global Attitudes survey, 84% of
Egyptians polled supported the death penalty for those who leave Islam; 77% supported whippings and cutting off of hands for theft and robbery; and 82% support
stoning a person who commits adultery.
</item 90>

<item 91>
Simon Blackburn
He retired as the professor of philosophy at the University of Cambridge in 2011, but remains a distinguished research professor of philosophy at the University
of North Carolina at Chapel Hill, teaching every fall semester. He is also a Fellow of Trinity College, Cambridge, and a member of the professoriate of New
College of the Humanities. He was previously a Fellow of Pembroke College, Oxford and has also taught full-time at the University of North Carolina as an Edna
J. Koury Professor. He is a former president of the Aristotelian Society, having served the 2009–2010 term. He was elected a Fellow of the British Academy in
2002 and a Foreign Honorary Fellow of the American Academy of Arts & Sciences in 2008.
</item 91>

<item 92>
Behala College
Behala College, established in 1963, is an undergraduate college in Kolkata, West Bengal, India. It is affiliated with the University of Calcutta.
</item 92>

<item 93>
Ivy League
The Ivy League is a collegiate athletic conference comprising sports teams from eight private institutions of higher education in the Northeastern United
States. The conference name is also commonly used to refer to those eight schools as a group beyond the sports context. The eight institutions are Brown
University, Columbia University, Cornell University, Dartmouth College, Harvard University, the University of Pennsylvania, Princeton University, and Yale
University. The term Ivy League has connotations of academic excellence, selectivity in admissions, and social elitism.
</item 93>

<item 94>
Ibrahim Shoukry
Ibrahim Shoukry was born on September 22, 1916 in Cairo to a wealthy well-reputed Egyptian family, son of Mahmoud Pasha Shoukry.
</item 94>

<item 95>
Ahmed Salah Hosny
Ahmed Salah Mohammed Hosny Hassan (born 11 July 1979) is a footballer from Egypt who played for VfB Stuttgart and the Egypt national football team. Recently,
Hosny turned to art since he has worked with Amr Diab and Mohamed Hamaki in composing songs in their music albums, and most recently he has played a role (Fu'ad
Hareedy) in the Egyptian series "Sharbat Looz" which has been premiered in the holy month of Ramadan (July 2012).
</item 95>

<item 96>
Mexico City
The National Autonomous University of Mexico (UNAM), located in Mexico City, is the largest university on the continent, with more than 300,000 students from
all backgrounds. Three Nobel laureates, several Mexican entrepreneurs and most of Mexico's modern-day presidents are among its former students. UNAM conducts
50% of Mexico's scientific research and has presence all across the country with satellite campuses, observatories and research centres. UNAM ranked 74th in the
Top 200 World University Ranking published by Times Higher Education (then called Times Higher Education Supplement) in 2006, making it the highest ranked
Spanish-speaking university in the world. The sprawling main campus of the university, known as Ciudad Universitaria, was named a World Heritage Site by UNESCO
in 2007.
</item 96>

<item 97>
University of Buckingham
The University of Buckingham (UB) is a non-profit, private university in the UK and the oldest of the country's five private universities. It is located in
Buckingham, England, and was founded as the University College at Buckingham (UCB) in 1973, admitting its first students in 1976. It was granted university
status by royal charter in 1983. Buckingham offers bachelor's degrees, master's degrees and doctoral degrees through five "schools" (or faculties) of study.
</item 97>

<item 98>
Ibrahim Shihata
At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School at the top of his class. He originally planned to continue his
education in the United States, but then received an offer from the Conseil d’Etat to work as a legal advisor in the Ministry of Health.
</item 98>

<item 99>
Hamma Hammami
Hamma Hammami was born on 8 January 1952 in El Aroussa, Tunisia. He is married to the human rights lawyer Radhia Nasraoui. Together they have three daughters,
Nadia, Oussaïma and Sarah.
</item 99>

<item 100>
Mahmoud Shakibi
Mahmoud Shakibi (born 1922 in Tehran, Iran) is a retired Iranian football player who played for Iran national football team and Shahin F.C. in the 1940s &
1950s.
</item 100>
=== END ITEM id=ba06043e86e5205d ===

=== ITEM id=216dc7e36dacd91f ===
Gold sentences and facts:
Sentence 0: The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
  Fact 0.0: Marchese Camillo Serafini held the post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano).
  Fact 0.1: Marchese Camillo Serafini held the post of Governor of Vatican City from the foundation of the state in 1929.
  Fact 0.2: Marchese Camillo Serafini held the post of Governor of Vatican City until his death in 1952.
  Fact 0.3: No successor was appointed to the post of Governor of Vatican City.
  Fact 0.4: The post of Governor of Vatican City was not mentioned in the Fundamental Law of Vatican City State.
  Fact 0.5: The Fundamental Law of Vatican City State was issued by Pope John Paul II on 26 November 2000.
  Fact 0.6: The Fundamental Law of Vatican City State entered into force on 22 February 2001.
Sentence 1: The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
  Fact 1.0: The Papal Basilica of St. Peter in the Vatican is also called simply St. Peter's Basilica.
  Fact 1.1: The Papal Basilica of St. Peter in the Vatican is Italian: Basilica Papale di San Pietro in Vaticano.
  Fact 1.2: St. Peter's Basilica is Latin: Basilica Sancti Petri.
  Fact 1.3: St. Peter's Basilica is an Italian Renaissance church.
  Fact 1.4: St. Peter's Basilica is in Vatican City.
  Fact 1.5: Vatican City is the papal enclave within the city of Rome.
Sentence 2: Đakovo Cathedral is the biggest sacral newly built building of Croatian historicism. The St. Peter Cathedral in Đakovo is the town's most famous landmark and the most important sacral object.
  Fact 2.0: Đakovo Cathedral is the biggest sacral newly built building of Croatian historicism.
  Fact 2.1: The St. Peter Cathedral in Đakovo is the town's most famous landmark.
  Fact 2.2: The St. Peter Cathedral in Đakovo is the most important sacral object in the town.

Retrieved items:
<item 1>
Đakovo Cathedral
The Đakovo Cathedral or Cathedral basilica of St. Peter () is the cathedral of the Roman Catholic Archdiocese of Đakovo-Osijek in Đakovo, Croatia.
</item 1>

<item 2>
Saint Sava
He is widely considered as one of the most important figures of Serbian history. Saint Sava is venerated by the Serbian Orthodox Church as its founder on . Many
artistic works from the Middle Ages to modern times have interpreted his career. He is the patron saint of Serbia, Serbs, and Serbian education. The Church of
Saint Sava in Belgrade is dedicated to him, built where the Ottomans burnt his remains in 1594 during an uprising in which the Serbs used icons of Sava as their
war flags; the church is one of the largest church buildings in the world.
</item 2>

<item 3>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 3>

<item 4>
Đakovo Cathedral
Đakovo Cathedral is the biggest sacral newly built building of Croatian historicism. The St. Peter Cathedral in Đakovo is the town's most famous landmark and
the most important sacral object.
</item 4>

<item 5>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 5>

<item 6>
Canonization of Pope John XXIII and Pope John Paul II
Pope John XXIII (25 November 1881 – 3 June 1963) and Pope John Paul II (18 May 1920 – 2 April 2005) reigned as popes of the Roman Catholic Church and the
sovereigns of Vatican City (respectively from 1958 to 1963 and 1978 to 2005). Their canonizations were held on 27 April 2014. The decision to canonize was made
official by Pope Francis on 5 July 2013 following the recognition of a miracle attributed to the intercession of John Paul II, while John XXIII was canonized
for his merits of opening the Second Vatican Council. The date of the canonization was assigned on 30 September 2013.
</item 6>

<item 7>
Innocenzo Ferrieri
Innocenzo Ferrieri (1810–1887) was an Italian cardinal of the Roman Catholic Church. Ferrieri was appointed Titular Archbishop of Side on 4 October 1847. He was
elevated to Cardinal on 13 March 1868 by Pope Pius IX and appointed Cardinal-Priest of the Cardinal Titular Church of Santa Cecilia on 24 September 1868.
</item 7>

<item 8>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 8>

<item 9>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 9>

<item 10>
Egidio Vagnozzi
Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church. He served as the second president of the Prefecture for
the Economic Affairs of the Holy See from 1968 until his death, and was elevated to the cardinalate in 1967.
</item 10>
=== END ITEM id=216dc7e36dacd91f ===
