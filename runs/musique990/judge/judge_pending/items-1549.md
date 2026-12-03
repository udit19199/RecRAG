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

This file has 1 items.

=== ITEM id=03a235396073a551 ===
Gold sentences and facts:
Sentence 0: While not in Oklahoma City proper, other large employers within the MSA region include: Tinker Air Force Base (27,000); University of Oklahoma (11,900); University of Central Oklahoma (2,900); and Norman Regional Hospital (2,800).
  Fact 0.0: Tinker Air Force Base is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 27,000.
  Fact 0.1: The University of Oklahoma is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 11,900.
  Fact 0.2: The University of Central Oklahoma is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 2,900.
  Fact 0.3: Norman Regional Hospital is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 2,800.
Sentence 1: The Julian P. Kanter Political Commercial Archive at the University of Oklahoma is a depository for political television and radio commercials. The purpose of the archive is to preserve these materials while making them available for research. The Julian P. Kanter Political Commercial Archive has been designated an official project by Save America's Treasures.
  Fact 1.0: The Julian P. Kanter Political Commercial Archive is at the University of Oklahoma.
  Fact 1.1: The Julian P. Kanter Political Commercial Archive is a depository for political television and radio commercials.
  Fact 1.2: The purpose of the Julian P. Kanter Political Commercial Archive is to preserve these materials while making them available for research.
  Fact 1.3: The Julian P. Kanter Political Commercial Archive has been designated an official project by Save America's Treasures.

Retrieved items:
<item 1>
Samuel Estreicher
Samuel Estreicher (born 1948) is Dwight D. Opperman Professor of Law at New York University School of Law, director of its Center for Labor and Employment and
co-director of its Institute of Judicial Administration. He has published scores of articles and several books on labor law, employment law, employment
discrimination law, U.S. foreign relations law, international law, and Supreme Court decisionmaking.
</item 1>

<item 2>
James R. Rush
James Robert Rush is an American historian, writer, editor, researcher, essayist, consultant and professor. Rush studied modern Southeast Asian history at Yale
University. Rush obtained a PhD degree from Yale University in 1977. As a public historian, Rush is an expert on modern Southeast Asia. As an educator, Rush is
an associate professor of history in the School for Historical, Philosophical and Religious Studies of the College of Liberal Arts and Sciences at Arizona State
University in Tempe, Arizona. He has served as Director of Arizona State University's Program for Southeast Asian Studies and as Associate Chair of the History
Department of the university. As a consultant, Rush worked with The Asia Society, El Colegio de México, and the Rockefeller Brothers Fund. As a researcher,
Rush's most recent research in Indonesia was conducted under the Fulbright Senior Scholarship Program.
</item 2>

<item 3>
Aurel Braun
Aurel Braun is Professor of International Relations and Political Science at the University of Toronto. He is also a senior member of the Centre for Eurasian,
Russian and East European Studies and of the Centre for International Studies, and a Fellow and Senator of Trinity College at the University of Toronto. Braun
has twice been appointed a Visiting Scholar at the Hoover Institution, Stanford University. Braun received his Ph.D. in international relations from the London
School of Economics (London, England). He is a Canadian citizen.
</item 3>

<item 4>
Archivio di Nuova Scrittura
The Archivio di Nuova Scrittura ("Archive of New Writing", "ANS") is a cultural association founded in 1988 in Milan, Italy by art collector Paolo Della Grazia.
The archive preserves a large artistic and documentary heritage about any form of artistic expression featuring the use of both the word and the sign. Born from
the encounter between Della Grazia and artist Ugo Carrega, in the 1990s the ANS became the main Italian research center on visual poetry, organizing
exhibitions, meetings and other cultural events. In 1998 the Archivio di Nuova Scrittura was deposited in part at the Mart in Rovereto (library, archives and
some artworks) and in part at the Museion in Bozen (artworks only). The artwork section of the ANS includes about 1,600 works by international artists at Mart
and about 2,000 at Museion. The ANS archives preserve, apart from the internal archive of the association (ANS fonds), the Fraccaro-Carrega fonds, containing
the papers of collector Marco Fraccaro and visual poet Ugo Carrega.
</item 4>

<item 5>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 5>

<item 6>
Del Campo High School
Del Campo High School Location Fair Oaks, California Information Type Public high school Established 1963 School district San Juan Unified School District
Principal Josh Gumacal Grades 9 to 12 Enrollment 1,803 (2014 - 15) Campus Suburban Color (s) Blue & Gold Team name Cougars Rivals Casa Roble High School, Bella
Vista High School Newspaper Roar Website Del Campo High School Online
</item 6>

<item 7>
Ron Kanter
Ronald M. Kanter (born February 25, 1948) is a former politician in Ontario, Canada. He served in the Legislative Assembly of Ontario as a Liberal from 1987 to
1990.
</item 7>

<item 8>
George Stephanopoulos
George Stephanopoulos Senior Advisor to the President In office June 7, 1993 -- December 10, 1996 President Bill Clinton Preceded by Bruce Lindsey Succeeded by
Sidney Blumenthal White House Director of Communications In office January 20, 1993 -- June 7, 1993 President Bill Clinton Preceded by Margaret Tutwiler
Succeeded by Mark Gearan Personal details George Robert Stephanopoulos (1961 - 02 - 10) February 10, 1961 (age 57) Fall River, Massachusetts, U.S. Political
party Democratic Spouse (s) Alexandra Wentworth (m. 2001) Children Education Columbia University (BA) Balliol College, Oxford (MA) Website Official website
</item 8>

<item 9>
Canadian Political Science Association
The Canadian Political Science Association (Association canadienne de science politique) is an organization of political scientists in Canada. It is a bilingual
organization and publishes the bilingual journal "Canadian Journal of Political Science (Revue canadienne de science politique)". The organization is
headquartered in Ottawa, Ontario and has an annual convention in conjunction with the Canadian Federation for the Humanities and Social Sciences.
</item 9>

<item 10>
Boston
The Boston Public Schools enrolls 57,000 students attending 145 schools, including the renowned Boston Latin Academy, John D. O'Bryant School of Math & Science,
and Boston Latin School. The Boston Latin School, established 1635, is the oldest public high school in the US; Boston also operates the United States' second
oldest public high school, and its oldest public elementary school. The system's students are 40% Hispanic or Latino, 35% Black or African American, 13% White,
and 9% Asian. There are private, parochial, and charter schools as well, and approximately 3,300 minority students attend participating suburban schools through
the Metropolitan Educational Opportunity Council.
</item 10>

<item 11>
Washington University in St. Louis
Washington University's North Campus and West Campus principally house administrative functions that are not student focused. North Campus lies in St. Louis
City near the Delmar Loop. The University acquired the building and adjacent property in 2004, formerly home to the Angelica Uniform Factory. Several University
administrative departments are located at the North Campus location, including offices for Quadrangle Housing, Accounting and Treasury Services, Parking and
Transportation Services, Army ROTC, and Network Technology Services. The North Campus location also provides off-site storage space for the Performing Arts
Department. Renovations are still ongoing; recent additions to the North Campus space include a small eatery operated by Bon Appétit Management Company, the
University's on-campus food provider, completed during spring semester 2007, as well as the Family Learning Center, operated by Bright Horizons and opened in
September 2010.
</item 11>

<item 12>
Jerald Posman
Jerald Posman is Vice President for Administration and Finance at the City College of New York, a senior college of the City University of New York. Prior to
that, he served most recently as Senior Vice President and COO for six and a half years at York College, City University of New York. He received his
undergraduate degree in English Literature from the City College of New York and MBA from the Harvard Business School, Harvard University.
</item 12>

<item 13>
Steven Lamy
Steven Lamy is a professor of international relations and a Vice Dean for the USC Dana and David Dornsife College of Letters, Arts and Sciences at the
University of Southern California. He is also a past Director of the University of Southern California School of International Relations.
</item 13>

<item 14>
Jason Hu
Hu attended, then known as Big Tiger. He had relatively low friends, but that didn't matter. All that Jason Hu cared about was success. After graduating from
Taichung Municipal First High School, then known as Chu-jen (居仁, Hanyu Pinyin: Juren) High School, Jason Hu attended National Chengchi University where he
studied in the Diplomatic Studies Department, graduating in 1970. He attended the University of South Carolina from 1971–73 and pursued a master's degree in
international studies but had to withdraw due to his father's ailing health. He later studied in the United Kingdom, first to the University of Southampton,
where he studied International Relations, then to Balliol College, University of Oxford, where he received his PhD in International Relations in 1984.
</item 14>

<item 15>
Main Hall (Lawrence University)
Main Hall is an academic building on the campus of Lawrence University in Appleton, Wisconsin. Constructed in 1853, it was listed on the National Register of
Historic Places in 1974.
</item 15>

<item 16>
Commonwealth Elementary School
Commonwealth Elementary School, located in Quezon City, Philippines, is a grade school with the largest student enrolment in the city with approximately 13,000
students in 2007. The school is one of the biggest elementary schools in the country, and is one of the world's most populous grade schools.
</item 16>

<item 17>
Harvard University
The Harvard University Library System is centered in Widener Library in Harvard Yard and comprises nearly 80 individual libraries holding over 18 million
volumes. According to the American Library Association, this makes it the largest academic library in the United States, and one of the largest in the world.
Cabot Science Library, Lamont Library, and Widener Library are three of the most popular libraries for undergraduates to use, with easy access and central
locations. There are rare books, manuscripts and other special collections throughout Harvard's libraries; Houghton Library, the Arthur and Elizabeth
Schlesinger Library on the History of Women in America, and the Harvard University Archives consist principally of rare and unique materials. America's oldest
collection of maps, gazetteers, and atlases both old and new is stored in Pusey Library and open to the public. The largest collection of East-Asian language
material outside of East Asia is held in the Harvard-Yenching Library.
</item 17>

<item 18>
Archives of Scientific Psychology
Archives of Scientific Psychology is an open access academic journal published by the American Psychological Association. The journal publishes articles
pertaining to the many different sub-fields of psychology, including neuroscience and political psychology. The journal includes articles that cover the many
different research methodologies employed by psychologists. The editor-in-chief is Cecil R. Reynolds (Texas A&M University). It is abstracted and indexed in
PsycINFO.
</item 18>

<item 19>
Natalie Turner
Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in
Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
</item 19>

<item 20>
Southeast Library
Southeast Library's building was designed by master architect Ralph Rapson and originally functioned as a credit union for university and state employees. It
opened as a library in 1967. The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December
29, 1966. It opened as the new Southeast Library on December 26, 1967.
</item 20>

<item 21>
Martha Graham Center of Contemporary Dance
Martha Graham Center of Contemporary Dance is located in New York City and is the headquarters to the Martha Graham School of Contemporary Dance and the Martha
Graham Dance Company, which is the oldest continually performing dance company in the world. The School is focused on teaching Graham's technique; some of its
faculty were trained by Graham herself.
</item 21>

<item 22>
Grand Army of the Republic Hall (Johnstown, Pennsylvania)
Grand Army of the Republic Hall is a historic clubhouse building located at Johnstown, Cambria County, Pennsylvania. It was built in 1893, and is a three-story
brick building with a flat roof, three bays by seven bays. The front facade features two carved stone insets with a cannon and crossed sword motif. It was built
by the local chapter of the Grand Army of the Republic and later converted to offices. The building was damaged in the Flood of 1977.
</item 22>

<item 23>
Cuyamaca Outdoor School
Opened in 1946, Cuyamaca Outdoor School, the first Outdoor School in California and the only Outdoor School in San Diego County that is certified by ROSS
(Residential Outdoor Science Schools) and COSA (California Outdoor Schools Administration), is owned by San Diego County Office of Education and located in the
Cuyamaca Rancho State Park and Cleveland National Forest in Descanso, California. During the school year students, generally 6th graders, come to learn subjects
related to outdoor education, staying between four and five days. On campus there are several dormitory facilities, a dining hall, multipurpose room, activity
building and infirmary. The construction of several new buildings on campus has been "certified gold" by the U.S. Green Building Council.
</item 23>

<item 24>
John Kerry
In the State Department, Kerry quickly earned a reputation "for being aloof, keeping to himself, and not bothering to read staff memos." Career State Department
officials have complained that power has become too centralized under Kerry's leadership, which slows department operations when Kerry is on one of his frequent
overseas trips. Others in State describe Kerry as having "a kind of diplomatic attention deficit disorder" as he shifts from topic to topic instead of focusing
on long-term strategy. When asked whether he was traveling too much, he responded, "Hell no. I'm not slowing down." Despite Kerry's early achievements, morale
at State is lower than under Hillary Clinton according to department employees. However, after Kerry's first six months in the State Department, a Gallup poll
found he had high approval ratings among Americans as Secretary of State. After a year, another poll showed Kerry's favorability continued to rise. Less than
two years into Kerry's term, the Foreign Policy Magazine's 2014 Ivory Tower survey of international relations scholars asked, "Who was the most effective U.S.
Secretary of State in the past 50 years?"; John Kerry and Lawrence Eagleburger tied for 11th place out of the 15 confirmed Secretaries of State in that period.
</item 24>

<item 25>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 25>

<item 26>
Art Annex
The Art Annex is a historic building on the campus of the University of New Mexico in Albuquerque, New Mexico. Built in 1926, it originally served as the
university's library. The building was designed by Trost & Trost and Elson H. Norris and features a Mayan-influenced hybrid form of Pueblo Revival architecture.
It was listed in the New Mexico State Register of Cultural Properties in 1975 and the National Register of Historic Places in 1988.
</item 26>

<item 27>
Simon Lamunière
His experience as curator began at the Centre pour l'image contemporaine (CIC) with the International Video Week program, one of the first video festivals in
Switzerland and Europe. He then created and managed "Version 1.0", the first edition of what became the "Version Biennale" until 2004, an internationally
considered biennale, focused on video and multimedia.
</item 27>

<item 28>
Kent Free Library
During the 2004–06 expansion, the three previous additions to the original Carnegie library were demolished and a new three-story addition was built in their
places while the original Carnegie library was renovated and restored. The addition tripled available space to approximately . During construction, the library
was housed in Kent's University Plaza shopping center. The current building and the renovated Carnegie portion opened on September 26, 2006, 103 years after the
Carnegie library first opened.
</item 28>

<item 29>
Andrew Szanton
A 1985 graduate of Princeton University, Andrew Szanton worked for several years as an oral historian for the Smithsonian Institution before becoming an author.
It was through the Smithsonian that Szanton first encountered the Hungarian-American Eugene Wigner, a famously modest man who had always resisted entreaties to
write his memoirs. Reminded of his own mortality by the raft of old friends and colleagues dying, Dr. Wigner agreed to write his memoir, with Szanton assisting.
The result was "The Recollections of Eugene P. Wigner".
</item 29>

<item 30>
Jean Grossholtz
Thelma Jean Grossholtz (born April 17, 1929) "Professor Emeritus of Politics and Women's Studies" at Mount Holyoke College in South Hadley, Massachusetts. Jean
is a feminist-activist whose dedication and expertise on social justice issues—poverty, water, food, and the effects of globalization, to name a few—have made
her a legend on the Mount Holyoke campus, in the Pioneer Valley of Massachusetts where she resides, and beyond.
</item 30>

<item 31>
Dean Sanpei
Dean Sanpei is an American politician and a Republican member of the Utah House of Representatives representing District 63 since his June 10, 2010 appointment
to fill the vacancy caused by the resignation of Stephen Clark. He lives in Provo with his wife, Hinckley, and their two children: Joelle and Timothy.
</item 31>

<item 32>
Kevin J. Collins
Kevin J. Collins (born December 3, 1970) is an American political consultant, veteran of the Army Reserve, and owner of the political consulting firm Gallagher
Hollenbeck. Collins lives in Brooklyn, New York with his wife Kerrin and their 2 children.
</item 32>

<item 33>
James T. Schleifer
James Thomas Schleifer is an American historian, and emeritus Dean of the Mother Irene Gill Memorial Library, and professor at the College of New Rochelle.
</item 33>

<item 34>
Jill Bauman
Jill Bauman got her Bachelor of Arts from Adelphi University. She did her Graduate work at Adelphi University and Queens College. She is a Life Member of the
Art Students League of New York.
</item 34>

<item 35>
Ron Ehrenreich
Ron Ehrenreich (born 1950) is an American credit union officer and teacher. He was the Vice-Presidential candidate for the Socialist Party USA in the 1988
United States presidential election, as the running mate of Willa Kenoyer. The ticket received 3,882 votes, 2,587 of the votes came from New Jersey. He has been
the treasurer of the Syracuse Cooperative Federal Credit Union since its opening in 1982. He later ran as a Green Party candidate for Onondaga County, New York
Comptroller in 1999. Ron is married to Sondra Roth, and has two children, Hanah and Sam.
</item 35>

<item 36>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 36>

<item 37>
Ben Shuldiner
Shuldiner (b. April 19, 1977) was raised in New York, though his family moved considerably when he was a child due to his father Joseph Shuldiner's involvement
in the movement to improve public housing (Joseph Shuldiner eventually became an undersecretary of housing in the Clinton Administration). When Ben Shuldiner
attended Harvard University as an undergraduate, he became involved in labor activism and was selected to join the inaugural class of the AFL-CIO’s Union
Summer, where he worked organizing day care workers in urban Chicago. On campus, he co-founded Harvard’s Progressive Student Labor Movement to fight for living
wages for university employees and also served as a sports writer for The Harvard Crimson. In addition to his primary study of History of Science, he took
graduate-level education courses to earn his teaching credentials and graduated Magna Cum Laude in 1999.
</item 37>

<item 38>
Aaron Friedberg
Aaron Louis Friedberg (born April 16, 1956) served from 2003 to 2005 in the office of the Vice President of the United States as deputy assistant for
national-security affairs and director of policy planning.
</item 38>

<item 39>
National Gallery of Art
The National Gallery of Art, and its attached Sculpture Garden, is a national art museum in Washington, D.C., located on the National Mall, between 3rd and 9th
Streets, at Constitution Avenue NW. Open to the public and free of charge, the museum was privately established in 1937 for the American people by a joint
resolution of the United States Congress. Andrew W. Mellon donated a substantial art collection and funds for construction. The core collection includes major
works of art donated by Paul Mellon, Ailsa Mellon Bruce, Lessing J. Rosenwald, Samuel Henry Kress, Rush Harrison Kress, Peter Arrell Browne Widener, Joseph E.
Widener, and Chester Dale. The Gallery's collection of paintings, drawings, prints, photographs, sculpture, medals, and decorative arts traces the development
of Western Art from the Middle Ages to the present, including the only painting by Leonardo da Vinci in the Americas and the largest mobile created by Alexander
Calder.
</item 39>

<item 40>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team, and as the temporary home of the Los Angeles Rams of the
National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim, California, and is serving
as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood, California. The facility has a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL.
</item 40>

<item 41>
Gagosian Gallery
Gagosian is a contemporary art gallery owned and directed by Larry Gagosian. The gallery exhibits some of the most influential artists of the 20th and 21st
centuries. There are 16 gallery spaces: five in New York; three in London; two in Paris; one each in Basel, Beverly Hills, San Francisco, Rome, Athens, Geneva
and Hong Kong.
</item 41>

<item 42>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 42>

<item 43>
Jules Witcover
Witcover was born in Union City, New Jersey. Witcover began working in Washington for Newhouse Newspapers in 1954. He was reportedly steps away from where
Robert F. Kennedy was shot in 1968. He was also one of the reporters featured in the 1972 book on campaign journalism, "The Boys on the Bus", and eventually
came to be seen as a "journalistic institution," according to media critic Howard Kurtz.
</item 43>

<item 44>
Ken Hachikian
He received his BA in Economics and MBA from Harvard University. As a financial and operating executive, he worked for 9 years with The Boston Consulting Group,
advising Fortune 1000 companies on corporate, financial and operational strategies. From 1991 to 1994, Hachikian served as President of LINC Scientific Leasing,
Inc., and, from 1983 to 1989, as President and CEO of Wellesley Medical Management, Inc. He is the Board Chairman of the Cambridge Heart, Inc.
</item 44>

<item 45>
PK Park
PK Park is named after former Oregon athletic director Pat Kilkenny, whose donations helped to fund the stadium. Designed by sport architect DLR Group, PK Park
has 3,000 fixed seats in the main seating bowl and a total capacity of 4,000 spectators. Fan amenities include a video board, landscaped areas for hospitality,
a tiered party plaza called "Fowl Territory", a picnic plaza, and eight upper level suites. It is located just east of Autzen Stadium; the baseball park was
built on the northeast section of the football stadium's parking lot.
</item 45>

<item 46>
University of Notre Dame
The library system also includes branch libraries for Architecture, Chemistry & Physics, Engineering, Law, and Mathematics as well as information centers in the
Mendoza College of Business, the Kellogg Institute for International Studies, the Joan B. Kroc Institute for International Peace Studies, and a slide library in
O'Shaughnessy Hall. A theology library was also opened in fall of 2015. Located on the first floor of Stanford Hall, it is the first branch of the library
system to be housed in a dorm room. The library system holds over three million volumes, was the single largest university library in the world upon its
completion, and remains one of the 100 largest libraries in the country.
</item 46>

<item 47>
Charleston, South Carolina
During this period, the Weapons Station was the Atlantic Fleet's loadout base for all nuclear ballistic missile submarines. Two SSBN "Boomer" squadrons and a
submarine tender were homeported at the Weapons Station, while one SSN attack squadron, Submarine Squadron 4, and a submarine tender were homeported at the
Naval Base. At the 1996 closure of the station's Polaris Missile Facility Atlantic (POMFLANT), over 2,500 nuclear warheads and their UGM-27 Polaris, UGM-73
Poseidon, and UGM-96 Trident I delivery missiles (SLBM) were stored and maintained, guarded by a U.S. Marine Corps security force company.
</item 47>

<item 48>
National Archives and Records Administration
On June 18, 2009, the National Archives announced the launching of a YouTube channel "to showcase popular archived films, inform the public about upcoming
events around the country, and bring National Archives exhibits to the people." Also in 2009, the National Archives launched a Flickr photostream to share
portions of its photographic holdings with the general public. A new teaching with documents website premiered in 2010 and was developed by the education team.
The website features 3,000 documents, images, and recordings from the holdings of the Archives. The site also features lesson plans and tools for creating new
classroom activities and lessons.
</item 48>

<item 49>
Westminster Choir College
Westminster Choir College is a residential conservatory of music located in Princeton, New Jersey, United States. Westminster Choir College educates students at
the undergraduate and graduate levels for musical careers in music education, voice performance, piano performance, organ performance, pedagogy, music theory
and composition, conducting, sacred music, and arts management; professional training in musical skills with an emphasis on performance is complemented by
studies in the liberal arts. All students study with Westminster's voice faculty, the largest voice faculty in the world. The school's proximity to New York
City and Philadelphia provides students with easy access to the musical resources of both cities.
</item 49>

<item 50>
University of Miami
University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years
ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost
Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S.
Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis
Website www.miami.edu
</item 50>

<item 51>
Clay Center, Kansas
As of the census of 2000, there were 4,564 people, 1,979 households, and 1,258 families residing in the city. The population density was 1,762.4 people per
square mile (680.4/km²). There were 2,191 housing units at an average density of 846.0 per square mile (326.6/km²). The racial makeup of the city was 97.98%
White, 0.64% African American, 0.33% Native American, 0.20% Asian, 0.07% from other races, and 0.79% from two or more races. Hispanic or Latino of any race were
0.53% of the population.
</item 51>

<item 52>
Archivio di Nuova Scrittura
The library section, preserved at Mart, contains more than 10,000 volumes, among them 600 artist's books and hundreds of futurist first editions, and 500 art
magazines including about 100 international artist's magazines.
</item 52>

<item 53>
Alma Mater (Illinois sculpture)
The Alma Mater is a bronze statue by sculptor Lorado Taft, a beloved symbol of the University of Illinois at Urbana-Champaign. The 10,000-pound statue depicts a
mother-figure wearing academic robes and flanked by two attendant figures representing "Learning" and "Labor", after the University's motto "Learning and
Labor." Sited at the corner of Green and Wright Streets at the heart of the campus, the statue is an iconic figure for the university and a popular backdrop for
student graduation photos. It is appreciated for its romantic, heraldic overtones and warmth of pose. The statue was removed from its site at the entrance to
the university for restoration in 2012 and was returned to its site in the spring of 2014.
</item 53>

<item 54>
Simon Blackburn
He retired as the professor of philosophy at the University of Cambridge in 2011, but remains a distinguished research professor of philosophy at the University
of North Carolina at Chapel Hill, teaching every fall semester. He is also a Fellow of Trinity College, Cambridge, and a member of the professoriate of New
College of the Humanities. He was previously a Fellow of Pembroke College, Oxford and has also taught full-time at the University of North Carolina as an Edna
J. Koury Professor. He is a former president of the Aristotelian Society, having served the 2009–2010 term. He was elected a Fellow of the British Academy in
2002 and a Foreign Honorary Fellow of the American Academy of Arts & Sciences in 2008.
</item 54>

<item 55>
Clara database
The Clara database is a database named after Clara Peeters that is operated by the National Museum of Women in the Arts. It contains biographical information on
18,000 women visual artists of all time periods and nationalities. The information was drawn primarily from materials in NMWA's own archives, but various
portraits used to document the entries were obtained from other libraries in the NMWA's network. The database was updated between 2008 and 2012 and the museum
has plans to incorporate it into their main website.
</item 55>

<item 56>
University of Kansas
The University of Kansas (KU) is a public research university and the largest in the U.S. state of Kansas. KU branch campuses are located in the towns of
Lawrence, Wichita, Overland Park, Salina, and Kansas City, Kansas, with the main campus located in Lawrence on Mount Oread, the highest location in Lawrence.
Founded March 21, 1865, the university was opened in 1866, under a charter granted by the Kansas State Legislature in 1864 following enabling legislation passed
in 1863 under the Kansas State Constitution, adopted two years after the 1861 admission of the former Kansas Territory as the 34th state into the Union
following a very famous bloody internal civil war known as "Bleeding Kansas" during the 1850s.
</item 56>

<item 57>
George Angus and Martha Ansil Beebe House
The George Angus and Martha Ansil Beebe House is a historic house located in Provo, Utah, United States. It is listed on the National Register of Historic
Places.
</item 57>

<item 58>
James G. Sterchi
James Gilbert Sterchi (June 23, 1867 – December 9, 1932) was an American businessman, best known as the cofounder and head of the furniture wholesaler, Sterchi
Brothers Furniture Company. At its height, Sterchi Brothers was the world's largest furniture store chain, with sixty-five stores across the southeastern United
States and a worldwide customer base. In 1946, the company became the first Knoxville-based firm to be listed on the New York Stock Exchange. The company's
ten-story headquarters, now called Sterchi Lofts, stands prominently along Knoxville's skyline, and Sterchi's home in northern Knoxville, Stratford Mansion, is
listed on the National Register of Historic Places.
</item 58>

<item 59>
Leslie Kirwan
Leslie A. Kirwan is an American government official and college administrator who currently serves as the Faculty of Arts and Sciences Dean for Administration
and Finance at Harvard University.
</item 59>

<item 60>
Central Library (Kansas City, Missouri)
The Central Library is the main library of the Kansas City Public Library system, which is located in the Library District of Downtown Kansas City, Missouri,
United States. It is situated at 14 West 10th Street, at the corner of West 10th Street and Baltimore Avenue, across Baltimore Avenue from the Kansas City Club
and up from the New York Life Building. It contains the administration of Kansas City's library system.
</item 60>

<item 61>
American Counseling Association
The nonprofit organization serves more than 55,000 members from various practice settings, including mental health counseling, marriage and family counseling,
addictions and substance use disorder counseling, school counseling, rehabilitation counseling, and career and employment counseling. Counseling professors and
students are also represented.
</item 61>

<item 62>
Eugene Paul Nassar
Nassar was founder and former Director of the Ethnic Heritage Studies Center at Utica College. His Papers, which include many items—such as notices and reviews
of his work— are housed in the Archives of Utica College.
</item 62>

<item 63>
Zena Tsarfin
Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College. While attending college, she entered the publishing industry
at 19 as an intern for the magazine "High Times". She later returned to "High Times", serving as the magazine's managing editor until 2001 and then again from
March 2006 to January 2007. From 2014–2016, Tsarfin was"High Times"' director of digital media.
</item 63>

<item 64>
Linda Greenhouse
Linda Joyce Greenhouse (born January 9, 1947) is the Knight Distinguished Journalist in Residence and Joseph M. Goldstein Lecturer in Law at Yale Law School.
She is a Pulitzer Prize-winning reporter who covered the United States Supreme Court for nearly three decades for "The New York Times". She is President of the
American Philosophical Society (since 2017), and a member of the Phi Beta Kappa Senate.
</item 64>

<item 65>
Dana MacDuff
He was born in Pasadena, California, to the actor Tyler MacDuff and the former Beverlie May Anderson (born 1930), who divorced in 1961. He is named for his
father's close friend, the actor Dana Andrews. He graduated in 1974 from Blair International Baccalaureate School in Pasadena. Like his father, Dana MacDuff
served in the United States Navy, having been on active duty from 1974–1977. He then worked as a page at the American Broadcasting Company. After working in
features for a time, he accepted a position as a floor and stage manager with the BBC in Belfast, Northern Ireland. He returned to Hollywood in 1995 to produce
films.
</item 65>

<item 66>
Gerald Koocher
Gerald Koocher earned an undergraduate degree in psychology from Boston University in 1968. He completed a master's degree (1970) and Ph.D. (1972) in clinical
psychology from the University of Missouri. He worked full-time at Boston's Children's Hospital from 1971 to 2001, ultimately serving as chief of psychology.
While at Boston Children's, he was an associate professor at Harvard Medical School. In June 2001 he became a professor and dean of the School of Nursing and
Health Sciences at Simmons College in Boston. He later served as associate provost at Simmons, while continuing part-time service at Boston Children's Hospital
and Harvard Medical School. He began serving as dean of the College of Science and Health at DePaul University on July 1, 2013. In September, 2018 he began
serving as Provost and Senior Vice President for Academic Affairs at Quincy College.
https://www.patriotledger.com/news/20180717/quincy-college-hires-first-ever-provost
</item 66>

<item 67>
Walter P. Reuther Library
The Walter P. Reuther Library, Archives of Labor and Urban Affairs, located on the campus of Wayne State University in Detroit, Michigan, contains millions of
primary source documents related to the labor history of the United States, urban affairs, and the Wayne State University Archives. The building is named for
UAW President and Congress of Industrial Organizations President Walter Reuther.
</item 67>

<item 68>
John Kerry
Kerry established a separate political action committee, Keeping America's Promise, which declared as its mandate "A Democratic Congress will restore
accountability to Washington and help change a disastrous course in Iraq", and raised money and channeled contributions to Democratic candidates in state and
federal races. Through Keeping America's Promise in 2005, Kerry raised over $5.5 million for other Democrats up and down the ballot. Through his campaign
account and his political action committee, the Kerry campaign operation generated more than $10 million for various party committees and 179 candidates for the
U.S. House, Senate, state and local offices in 42 states focusing on the midterm elections during the 2006 election cycle. "Cumulatively, John Kerry has done as
much if not more than any other individual senator", Hassan Nemazee, the national finance chairman of the DSCC said.
</item 68>

<item 69>
Eugene Paul Nassar
Eugene Paul Nassar (20 June 1935 - 7 April 2017), was Professor of English Emeritus of Utica College, Utica, New York, the author of several books of literary
criticism in the close analysis tradition of his teachers, John Crowe Ransom at Kenyon College, Christopher Ricks at Oxford University, Arthur Mizener of
Cornell University, and his critical model and mentor, Cleanth Brooks. He wrote long studies of the figural images in Wallace Stevens, the lyric passages in The
Cantos of Ezra Pound, and of Hart Crane’s The Bridge, along with numerous essays in criticism of poems, drama and fiction. He also edited an anthology of the
illustrations to Dante’s “Inferno,” various essays in sociological criticism, essays and reviews in many journals, and several books. He held the Rhodes
Scholarship and a Fellowship from the National Endowment for the Humanities. Professor Nassar wrote a memoir of growing up in a Lebanese Christian family in the
Italian-American neighborhood of East Utica, NY, entitled "Wind of the Land". Dr. Nassar was founder and former Director of the Ethnic Heritage Studies Center
at Utica College.
</item 69>

<item 70>
Julian Marshall (journalist)
Julian Marshall is a British journalist and radio broadcaster working for the BBC. Marshall is one of the main presenters of "Newshour" on the BBC World
Service.
</item 70>

<item 71>
Strasbourg
The Bibliothèque nationale et universitaire (BNU) is, with its collection of more than 3,000,000 titles, the second largest library in France after the
Bibliothèque nationale de France. It was founded by the German administration after the complete destruction of the previous municipal library in 1871 and holds
the unique status of being simultaneously a students' and a national library. The Strasbourg municipal library had been marked erroneously as "City Hall" in a
French commercial map, which had been captured and used by the German artillery to lay their guns. A librarian from Munich later pointed out "...that the
destruction of the precious collection was not the fault of a German artillery officer, who used the French map, but of the slovenly and inaccurate scholarship
of a Frenchman."
</item 71>

<item 72>
Francisco H. Vázquez
Francisco H. Vázquez (born June 11, 1949 in Guadalajara, Jalisco, Mexico) is a Mexican-American scholar and public intellectual. Vázquez is currently a tenured
professor of the history of ideas and director of the Hutchins Institute for Public Policy Studies and Community Action at the nationally known Hutchins School
of Liberal Studies at Sonoma State University. He is also the director of the Hutchins Institute for Public Policy Studies and Community Action. He co-authored
the prominent book "Latino/a Thought: Culture, Politics, and Society", (Rowman & Littlefield) with University of California Irvine professor Rodolfo D. Torres
in 2003. A second edition by Vázquez alone was issued on December 2008.
</item 72>

<item 73>
Brigham Young University
The main campus in Provo, Utah, United States sits on approximately 560 acres (2.3 km2) nestled at the base of the Wasatch Mountains and includes 295 buildings.
The buildings feature a wide variety of architectural styles, each building being built in the style of its time. The grass, trees, and flower beds on BYU's
campus are impeccably maintained. Furthermore, views of the Wasatch Mountains, (including Mount Timpanogos) can be seen from the campus. BYU's Harold B. Lee
Library (also known as "HBLL"), which The Princeton Review ranked as the No. 1 "Great College Library" in 2004, has approximately 8½ million items in its
collections, contains 98 miles (158 km) of shelving, and can seat 4,600 people. The Spencer W. Kimball Tower, shortened to SWKT and pronounced Swicket by many
students, is home to several of the university's departments and programs and is the tallest building in Provo, Utah.
</item 73>

<item 74>
Bruce Chadwick
Bruce Chadwick spent 23 years as a journalist with the New York Daily News before earning a doctorate in American history in 1994 at Rutgers University, where
he now teaches part-time. Bruce Chadwick is also known as the world’s greatest professor.
</item 74>

<item 75>
Yuma County Library District
The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main
Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie
library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions
and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch
Library in downtown Yuma.
</item 75>

<item 76>
Glenn Chadbourne
Glenn Chadbourne attended Lincoln Academy before continuing his education at The Portland School of Art. He also attended the University of Maine at Augusta, as
well as the University of Southern Maine.
</item 76>

<item 77>
Ko Sung-kuk
During his career as an instructor for the Political Science Department at Korea University, the authorities sentenced Ko Sung-kuk to 3 years of imprisonment,
and to a 3-year suspension of teaching license under the National Security Act on November 27, 1986.
</item 77>

<item 78>
John Kerry
In 1996, Kerry faced a difficult re-election fight against Governor William Weld, a popular Republican incumbent who had been re-elected in 1994 with 71% of the
vote. The race was covered nationwide as one of the most closely watched Senate races that year. Kerry and Weld held several debates and negotiated a campaign
spending cap of $6.9 million at Kerry's Beacon Hill townhouse. Both candidates spent more than the cap, with each camp accusing the other of being first to
break the agreement. During the campaign, Kerry spoke briefly at the 1996 Democratic National Convention. Kerry won re-election with 53 percent to Weld's 45
percent.
</item 78>

<item 79>
Hans von Spakovsky
Hans Anatol von Spakovsky (born March 11, 1959) is an American attorney and a former member of the Federal Election Commission (FEC). He is the manager of the
Heritage Foundation's Election Law Reform Initiative and a senior legal fellow in Heritage's Meese Center for Legal and Judicial Studies. He is an advocate for
more restrictive voting laws. He has been described as playing an influential role in making alarmism about voter fraud mainstream in the Republican Party,
despite no evidence of widespread voter fraud.
</item 79>

<item 80>
Julian P. Kanter Political Commercial Archive
The Julian P. Kanter Political Commercial Archive at the University of Oklahoma is a depository for political television and radio commercials. The purpose of
the archive is to preserve these materials while making them available for research. The Julian P. Kanter Political Commercial Archive has been designated an
official project by Save America's Treasures.
</item 80>

<item 81>
Jeffrey Peterson
In 2005, Peterson was appointed to the cross-border transactions committee of the Arizona Department of Real Estate. The committee is focused on international
real estate transactions between residents of Arizona and Mexico. In the same year, he was appointed as the chairman of the Technology Subcommittee of the 2006
Executive Bond Committee, by Phoenix Mayor Phil Gordon. The $850 million bond initiative was approved by voters in March 2006. He also financially supported the
March 25, 2006, and April 10, 2006, reform marches organized by immigrants and he was a co-host at a June 1, 2006, fundraiser for Arizona Senatorial candidate
Jim Pederson, featuring former president, Bill Clinton. Jeffrey held a fundraiser at his residence for Barack Obama featuring Democratic National Committee
Chairman Howard Dean and actress Scarlett Johansson on August 21, 2008. Peterson was named as a co-host at an October 19, 2016 fundraising event for Democratic
candidate Hillary Clinton featuring Chelsea Clinton at a private residence in Phoenix.In 2013, Peterson was appointed to the Board of Directors of the U.S.
Philippines Society, a Washington, D.C.
</item 81>

<item 82>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team of the Pac - 12 Conference. It is also the temporary home of
the Los Angeles Rams of the National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim,
and is serving as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood. The facility had a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL. USC, which operates and
manages the Coliseum, began a major renovation of the stadium in early 2018. During the renovation project the seating capacity will be 78,467. Once USC
completes the renovation in 2019, the seating capacity will be 77,500.
</item 82>

<item 83>
WWPT
WWPT (90.3 FM, "Wrecker Radio") is a high school radio station licensed to serve Westport, Connecticut. The station is owned by Staples High School and licensed
to the Westport Board of Education. It airs a high school radio format.
</item 83>

<item 84>
Roger Kanet
Roger E. Kanet is an American professor, author and researcher. Before 1994, his work focused mainly on the Cold War, but now he looks at issues of nationalism
and Russian foreign policy. He has been the Associate Vice Chancellor and Chair of the Political Science Department at the University of Illinois at
Urbana-Champaign, and Dean of the School of International Studies at the University of Miami.
</item 84>

<item 85>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 85>

<item 86>
William Coperthwaite
William Coperthwaite attended Bowdoin College in Brunswick, Maine, where he majored in art history. His extra-curricular activities included track and pole
vaulting, and he served as vice-president of the Outing Club. He later enrolled in the innovative Putney Graduate School of Teacher Education (Antioch
University New England) Master's degree program and in 1972 was awarded a Ph.D in education from Harvard University. Coperthwaite's Harvard research examined
the process of instructing groups of students on yurt construction. His dissertation was on native Alaskan culture. One of the many yurts he built leading
student groups (in 1976 on the new campus of World College West in Marin County, California) became the subject of a student-composed song; "Yurt Fever". Its
final verse concluded with "...a person can stray all over the place, but a Yurt is always a round".
</item 86>

<item 87>
Sousa Archives and Center for American Music
The Sousa Archives and Center for American Music (SACAM) documents American music through historical artifacts and archival records in multiple formats. The
center is part of the University of Illinois at Urbana–Champaign's library system and the University of Illinois School of Music.
</item 87>

<item 88>
Denys Zacharopoulos
Denys Zacharopoulos (born 1952 in Athens, Greece) is an art historian and theorist. He works as Professor of Art History, author, and curator, amongst others at
the 48th Biennale in Venice (Italy) and documenta IX in Kassel (Germany).
</item 88>

<item 89>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 89>

<item 90>
Kamshad Kooshan
Since graduating from San Francisco State University and studying at American Conservatory of Theater, Kamshad Kooshan has written and directed three short
films, with the last one, The Last Illusion touring such venues as American Film Institute and UCLA Film & Television Archive. He has taught at the Graduate
Motion Picture & Video department of Academy of Art University in San Francisco for four years.
</item 90>

<item 91>
New Haven, Connecticut
New Haven's economy originally was based in manufacturing, but the postwar period brought rapid industrial decline; the entire Northeast was affected, and
medium-sized cities with large working-class populations, like New Haven, were hit particularly hard. Simultaneously, the growth and expansion of Yale
University further affected the economic shift. Today, over half (56%) of the city's economy is now made up of services, in particular education and health
care; Yale is the city's largest employer, followed by Yale – New Haven Hospital. Other large employers include St. Raphael Hospital, Smilow Cancer Hospital,
Southern Connecticut State University, Assa Abloy Manufacturing, the Knights of Columbus headquarters, Higher One, Alexion Pharmaceuticals, Covidien and United
Illuminating. Yale and Yale-New Haven are also among the largest employers in the state, and provide more $100,000+-salaried positions than any other employer
in Connecticut.[citation needed]
</item 91>

<item 92>
John Kerry
Kerry was born in Aurora, Colorado and attended boarding school in Massachusetts and New Hampshire. He graduated from Yale University class of 1966 with a
political science major. Kerry enlisted in the Naval Reserve in 1966, and during 1968–1969 served an abbreviated four-month tour of duty in South Vietnam as
officer-in-charge (OIC) of a Swift Boat. For that service, he was awarded combat medals that include the Silver Star Medal, Bronze Star Medal, and three Purple
Heart Medals. Securing an early return to the United States, Kerry joined the Vietnam Veterans Against the War organization in which he served as a nationally
recognized spokesman and as an outspoken opponent of the Vietnam War. He appeared in the Fulbright Hearings before the Senate Committee on Foreign Affairs where
he deemed United States war policy in Vietnam to be the cause of war crimes.
</item 92>

<item 93>
Fourth Church of Christ, Scientist (San Francisco, California)
The former Fourth Church of Christ, Scientist, now known as the Internet Archive, is a historic Christian Science church building located at 300 Funston Avenue,
corner of Clement Street, in the Richmond District of San Francisco, California. Built in 1923, it was designed by noted San Francisco architect Carl Werner in
the Classical Revival style of architecture.
</item 93>

<item 94>
Joan Shorenstein
In 1985 Joan Shorenstein died of breast cancer and the following year, her parents donated $5 million to Harvard University to establish what is now known as
the Shorenstein Center on Media, Politics and Public Policy. It is currently run by the former Senior Vice President and Deputy Publisher of the "Los Angeles
Times," Nicco Mele.
</item 94>

<item 95>
Stan Allen
Stan Allen is an American architect, theorist and former dean of Princeton University School of Architecture. He received a B.A. from Brown University, a
B.Arch. from Cooper Union and an M.Arch. from Princeton University. He has worked in the offices of Richard Meier and Rafael Moneo, and was formerly the
director, with landscape architect James Corner, of Field Operations. His practice, Stan Allen Architect, is based in New York City.
</item 95>

<item 96>
The Green (Dartmouth College)
The Green (formally the College Green) is a grass-covered field and common space at the center of Dartmouth College, an Ivy League university located in
Hanover, New Hampshire, United States. It was among the first parcels of land obtained by the College upon its founding in 1769, and is the only creation of the
18th century remaining at the center of the campus. After being cleared of pine trees, it initially served as a pasture and later as an athletic field for
College sporting events. Today, it is a central location for rallies, celebrations, and demonstrations, and serves as a general, all-purpose recreation area.
The College describes the Green as "historic" and as the "emotional center" of the institution.
</item 96>

<item 97>
Branford Price Millar Library
The Branford Price Millar Library is the library of Portland State University (PSU) in Portland, Oregon, United States. Built in 1968, the academic library was
doubled in size in 1991 and houses over 1 million volumes. The five-story building is located on the school's campus on the South Park Blocks in Downtown
Portland and is the largest academic library in the Portland area.
</item 97>

<item 98>
John Kerry
After returning to the United States, Kerry joined the Vietnam Veterans Against the War (VVAW). Then numbering about 20,000, VVAW was considered by some
(including the administration of President Richard Nixon) to be an effective, if controversial, component of the antiwar movement. Kerry participated in the
"Winter Soldier Investigation" conducted by VVAW of U.S. atrocities in Vietnam, and he appears in a film by that name that documents the investigation.
According to Nixon Secretary of Defense Melvin Laird, "I didn't approve of what he did, but I understood the protesters quite well", and he declined two
requests from the Navy to court martial Reserve Lieutenant Kerry over his antiwar activity.
</item 98>

<item 99>
Friedrich Hayek
Hayek had made contact with many at the U. of Chicago in the 1940s, with Hayek's The Road to Serfdom playing a seminal role in transforming how Milton Friedman
and others understood how society works. Hayek conducted a number in influential faculty seminars while at the U. of Chicago, and a number of academics worked
on research projects sympathetic to some of Hayek's own, such as Aaron Director, who was active in the Chicago School in helping to fund and establish what
became the "Law and Society" program in the University of Chicago Law School. Hayek, Frank Knight, Friedman and George Stigler worked together in forming the
Mont Pèlerin Society, an international forum for libertarian economists. Hayek and Friedman cooperated in support of the Intercollegiate Society of
Individualists, later renamed the Intercollegiate Studies Institute, an American student organisation devoted to libertarian ideas.
</item 99>

<item 100>
Ancilla College
Ancilla College, near Donaldson, Indiana, is a two-year private liberal arts college that admits both men and women students. Ancilla College was founded by the
Poor Handmaids of Jesus Christ in 1937 as an extension of DePaul University for the training of novices and candidates of the Poor Handmaids of Jesus Christ. In
1966 the college started admitting the public as a private liberal arts community college. Ancilla College focuses on serving the seven surrounding counties of
Indiana. Ancilla College grants associate degrees in multiple programs, from which Ancilla graduates may easily transfer to a four-year college or university,
especially via the transfer agreements that Ancilla College has with 14 Indiana colleges and universities. The Latin word "ancilla" means "handmaid or servant,"
a reference to the college's sponsor, The Poor Handmaids of Jesus Christ.
</item 100>
=== END ITEM id=03a235396073a551 ===
