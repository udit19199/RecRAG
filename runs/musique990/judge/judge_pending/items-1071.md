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

=== ITEM id=0e948d9d1030fa10 ===
Gold sentences and facts:
Sentence 0: Brooklyn College is a public college in Brooklyn, New York City. It is part of the City University of New York.
  Fact 0.0: Brooklyn College is a public college in Brooklyn, New York City.
  Fact 0.1: Brooklyn College is part of the City University of New York.
Sentence 1: Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries. McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic, music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides much of the missing mathematical detail for what scholars often call the Music of the Spheres.
  Fact 1.0: Ernest Glenn McClain was born August 6, 1918 in Massillon, Ohio.
  Fact 1.1: Ernest Glenn McClain died April 25, 2014 in Washington, DC.
  Fact 1.2: Ernest Glenn McClain was professor emeritus of music at Brooklyn College.
  Fact 1.3: Ernest Glenn McClain is known for his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical texts.
  Fact 1.4: McClain's writings offer a musical-mathematical explanation of crucial passages in texts of world literature.
  Fact 1.5: The texts of world literature include the Bible, the Rig Veda, the Egyptian Book of the Dead, and Plato.
  Fact 1.6: All of these passages deal with numbers that McClain claimed had either been ignored or misinterpreted throughout the centuries.
  Fact 1.7: McClain's explanation is based on the meanings of these numbers within the context of the quadrivium.
  Fact 1.8: The quadrivium is the four ancient mathematical disciplines of arithmetic, music, geometry and astronomy.
  Fact 1.9: McClain discovered identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and Greece.
  Fact 1.10: McClain's discovery suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe.
  Fact 1.11: McClain's work provides much of the missing mathematical detail for what scholars often call the Music of the Spheres.

Retrieved items:
<item 1>
Terry Nelson (musician)
Terry Nelson Skinner (born August 24, 1947) was an American disc jockey from Russellville, Alabama, United States. Together with a group of studio musicians,
Nelson released a single in 1971 under the name C. Company featuring Terry Nelson. The single, entitled "Battle Hymn of Lt. Calley", was a spoken-word recording
with a musical background which defended William Calley and the incident at My Lai, for which Calley was court-martialed in 1970-71. Originally issued on a
small local label, Quickit Records, it was reissued nationally on Plantation Records in April 1971. The single reached No. 37 on the "Billboard" Hot 100 charts
and No. 49 on Hot Country Songs.
</item 1>

<item 2>
Newgate Education Center
Newgate School is a post-secondary non-profit vocational-technical school for residents of Minneapolis and Saint Paul, Minnesota and the surrounding area.
Newgate provides tuition-free automotive vocational training and technical career placement opportunities for low income adults. It offers professional
automotive technical certification in three areas: Auto-body Repair, Auto mechanics and Detailing. Graduates are qualified to work as career apprentices in the
auto services industry. Newgate’s practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional
educational settings or for whom English is a second language. In 1981, Newgate pioneered the concept of using the sales of car donations as the single funding
source for the school, thereby eliminating the dependence on tax-based government funding for support. Newgate began its Wheels for Women Program in 1996.
Donated cars are repaired by the students and provided at no cost to single moms referred by social service agencies like the Jeremiah Program or Lutheran
Social Services. Newgate provides approximately 50 cars per year through the Wheels program. In 2004, with bonds financed by the City of Minneapolis, the school
constructed a new modern training facility and expanded its Auto Mechanics Training program.
</item 2>

<item 3>
Maynard Evans High School
Maynard Evans High School is a high school located in Orlando, Florida, United States, served by Orange County Public Schools. The school's name is often
shortened to "Evans High School" or "E-HIGH", and the mascot for the school are the Trojans.
</item 3>

<item 4>
Oklahoma City
While not in Oklahoma City proper, other large employers within the MSA region include: Tinker Air Force Base (27,000); University of Oklahoma (11,900);
University of Central Oklahoma (2,900); and Norman Regional Hospital (2,800).
</item 4>

<item 5>
Yoko Matsuoka McClain
Yoko Matsuoka McClain (January 1, 1924 – November 2, 2011) was a Japanese-born American professor of Japanese language and literature at the University of
Oregon. She was the granddaughter of Japanese novelist, Natsume Sōseki, from her maternal lineage.
</item 5>

<item 6>
Equity Music Group
Equity Music Group was an American country music record label founded in 2003 by singer Clint Black. The label was distributed by Koch Entertainment (now E1
Entertainment).
</item 6>

<item 7>
Randy Conrads
Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc.
Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001
Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
</item 7>

<item 8>
Lyall Stuart Scott
Lyall Stuart Scott was educated at the High School of Glasgow and Strathallan School, Perthshire; graduating from the University of Glasgow in 1943. Thereafter,
he joined the Royal Army Medical Corps, serving in Italy and Austria, where he was appointed Deputy Assistant Director of Medical Services for the Eighth Army.
</item 8>

<item 9>
Clement Claiborne Clay
Clement Claiborne Clay (December 13, 1816 – January 3, 1882), also known as C. C. Clay, Jr., was a United States Senator (Democrat) from the state of Alabama
from 1853 to 1861, and a Confederate States Senator from Alabama from 1862 to 1864. His portrait appeared on the Confederate one-dollar note (4th issue and
later).
</item 9>

<item 10>
Ancilla College
Ancilla College, near Donaldson, Indiana, is a two-year private liberal arts college that admits both men and women students. Ancilla College was founded by the
Poor Handmaids of Jesus Christ in 1937 as an extension of DePaul University for the training of novices and candidates of the Poor Handmaids of Jesus Christ. In
1966 the college started admitting the public as a private liberal arts community college. Ancilla College focuses on serving the seven surrounding counties of
Indiana. Ancilla College grants associate degrees in multiple programs, from which Ancilla graduates may easily transfer to a four-year college or university,
especially via the transfer agreements that Ancilla College has with 14 Indiana colleges and universities. The Latin word "ancilla" means "handmaid or servant,"
a reference to the college's sponsor, The Poor Handmaids of Jesus Christ.
</item 10>

<item 11>
Walter P. Reuther Library
The Walter P. Reuther Library, Archives of Labor and Urban Affairs, located on the campus of Wayne State University in Detroit, Michigan, contains millions of
primary source documents related to the labor history of the United States, urban affairs, and the Wayne State University Archives. The building is named for
UAW President and Congress of Industrial Organizations President Walter Reuther.
</item 11>

<item 12>
A. Carl Helmholz
Helmholz was born in Evanston, Illinois on May 24, 1915. He attended the Shattuck School military academy in Faribault, Minnesota, following which he went to
Harvard University for his undergraduate education. In 1936, Helmholz won a fellowship to study at the Cambridge University for one year. On the advice of his
family neighbour and future Nobel laureate Luis Alvarez, Helmolz moved to the University of California, Berkeley for his graduate education.
</item 12>

<item 13>
University of Notre Dame
The university first offered graduate degrees, in the form of a Master of Arts (MA), in the 1854–1855 academic year. The program expanded to include Master of
Laws (LL.M.) and Master of Civil Engineering in its early stages of growth, before a formal graduate school education was developed with a thesis not required
to receive the degrees. This changed in 1924 with formal requirements developed for graduate degrees, including offering Doctorate (PhD) degrees. Today each of
the five colleges offer graduate education. Most of the departments from the College of Arts and Letters offer PhD programs, while a professional Master of
Divinity (M.Div.) program also exists. All of the departments in the College of Science offer PhD programs, except for the Department of Pre-Professional
Studies. The School of Architecture offers a Master of Architecture, while each of the departments of the College of Engineering offer PhD programs. The College
of Business offers multiple professional programs including MBA and Master of Science in Accountancy programs. It also operates facilities in Chicago and
Cincinnati for its executive MBA program.
</item 13>

<item 14>
University of Notre Dame
It also operates facilities in Chicago and Cincinnati for its executive MBA program. Additionally, the Alliance for Catholic Education program offers a Master
of Education program where students study at the university during the summer and teach in Catholic elementary schools, middle schools, and high schools across
the Southern United States for two school years.
</item 14>

<item 15>
Graham Higman
Higman was born in Louth, Lincolnshire and attended Sutton High School, Plymouth, winning a scholarship to Balliol College, Oxford. In 1939 he co-founded The
Invariant Society, the student mathematics society, and earned his DPhil from the University of Oxford in 1941. His thesis, "The units of group-rings", was
written under the direction of J. H. C. Whitehead.
</item 15>

<item 16>
Russell T. McCutcheon
Russell Tracey McCutcheon (born 1961) is a Canadian religion scholar with a PhD in religious studies from the University of Toronto in 1995. He is a professor
and was department chair from 2001 to 2009 at the University of Alabama. He was one of the editors of the quarterly periodical "Method & Theory in the Study of
Religion", 1997–2001. In 2005, McCutcheon was elected President of the Council of Societies for the Study of Religion, headquartered at Rice University. He is
the founder and series editor for the anthology series, Critical Categories in the Study of Religion.
</item 16>

<item 17>
Rochester Community Schools (Michigan)
Rochester Community Schools District serves Rochester, the majority of both Oakland Township, and Rochester Hills, as well as parts of Orion Township and Auburn
Hills in northeast Oakland County and parts of Shelby Township and Washington Township in northwest Macomb County, in the U.S. state of Michigan. It currently
has upwards of 14,500 students in 21 buildings, all located in Rochester Hills and Oakland Township, Michigan. The Administration Center is located in the city
of Rochester.
</item 17>

<item 18>
Philip Hallie
Philip Paul Hallie (1922–1994) was an author, philosopher and professor at Wesleyan University for 32 years. During World War II he served in the US Army. His
degrees were from Harvard, Oxford (where he was a Rhodes Scholar at Jesus College from 1949 to 1951) and Grinnell College.
</item 18>

<item 19>
Jonathan Alder High School
Jonathan Alder High School is an NCA accredited public high school located in Plain City, Ohio. It is the only high school in the Jonathan Alder Local School
District. The school, as well as the district, are named after Jonathan Alder, the first white settler in Madison County.
</item 19>

<item 20>
Jack Clay
A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 -
1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 -
1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director
for eight years.
</item 20>

<item 21>
Technical Education Center Osceola
The Technical Education Center Osceola (TECO) is an institution in unincorporated Osceola County, Florida, United States designed to train individuals for
entry-level employment and to improve current job skills for employed students. In August 1999 the "Professional And Technical High School (PATHS)" opened on
TECO’s Central Florida campus. PATHS allows high school students from all over the Osceola County School District to take advantage of TECO’s technical
programs.
</item 21>

<item 22>
J. Percy Page High School
J. Percy Page High School is a high school located in Edmonton, Alberta, Canada in the southern neighbourhood of Mill Woods. It borders the Catholic High School
of Holy Trinity, and the multi-recreational Mill Woods Park. The school offers many opportunities for students including an Advanced Placement (AP) program, CTS
courses and a Registered Apprenticeship Program (R.A.P.).
</item 22>

<item 23>
Black Cobain
Black Cobain attended Virginia State University, graduated magna cum laude, and obtained employment at the Boys & Girls Club, uncertain he could make a viable
living and income from his ambitions as an emcee. During this time, he linked with long-time friend and mentor, Le'Greg O. Harrison, and under his direction
began to professionalize his sound and actively exploit his talent through local performances, collaborations, sets, and freestyles. In 2009, Black signed to
The Board Administration as their first official signee and shortly thereafter left full-time employment to fully pursue emceeing as a career.
</item 23>

<item 24>
Jim McIntyre (basketball)
Reverend James McIntyre (1927 – December 10, 2005) was an American basketball player for the University of Minnesota from 1945–46 to 1948–49. A native of
Minneapolis, Minnesota, he led Patrick Henry High School to two state championships before becoming a two-time consensus All-American at Minnesota. McIntyre is
recognized as being the University of Minnesota's first true "big man." Standing at and playing the center position, he was especially large for players of the
late 1940s era. During his career, he was a two-time First Team All-Big Ten Conference and one-time Second Team All-Big Ten selection. McIntyre scored
1,223 points and had set a then-single season Minnesota scoring record of 360 points.
</item 24>

<item 25>
Eugene Paul Nassar
Nassar was founder and former Director of the Ethnic Heritage Studies Center at Utica College. His Papers, which include many items—such as notices and reviews
of his work— are housed in the Archives of Utica College.
</item 25>

<item 26>
Alexis Caswell Angell
Angell was the son of James Burrill Angell and Sarah Swope Caswell, and was named for his maternal grandfather, Alexis Caswell, later President of Brown
University. Angell was 14 when his family moved to Ann Arbor, Michigan when his father was appointed President of the University of Michigan. In 1880, he
married Fanny Cary Cooley, daughter of Law Professor Thomas McIntyre Cooley.
</item 26>

<item 27>
Ozona High School
Ozona High School is a public high school located in Ozona, Texas (USA) and classified as a 2A school by the UIL. It is part of the Crockett County Consolidated
Common School District which covers all of Crockett County. Although the district is county-wide, the high school goes by Ozona. Ozona High School is known for
the Lion Band. Although there is a lack of an FFA, CDE and LDE program, there is a stock show and 4-H program that is strong in the community. In 2015, the
school was rated "Met Standard" by the Texas Education Agency.
</item 27>

<item 28>
Mount Meigs Campus
The Mount Meigs Campus is a juvenile corrections facility of the Alabama Department of Youth Services located in Mount Meigs, unincorporated Montgomery County;
the campus serves as the agency's administrative headquarters. The campus, which can house 264 boys, is next to Interstate 85 North and about east of Downtown
Montgomery. Since 2015, the separate J. Walter Wood Treatment facility for 24 girls is also located in the Mount Meigs Campus.
</item 28>

<item 29>
Chris Klaus
Christopher W. Klaus (born 1973 in Sarasota, Florida) is an American technology entrepreneur. He was founder and CTO of Internet Security Systems (ISS), a
company which he started in the early 1990s, and then sold to IBM in 2006 for $1.3B. As of 2016, he is the CEO of Kaneva, a game company which he founded in
2004, and also the main financier for multiple business accelerators in the Atlanta area.
</item 29>

<item 30>
Perry Belmont
He attended Everest Military Academy in Hamden, Connecticut; and graduated from Harvard College in 1872; attended the law school in the University of Berlin;
and graduated from the Columbia Law School in 1876. He was admitted to the bar that same year.
</item 30>

<item 31>
Emmanuel Christian Seminary
Emmanuel Christian Seminary (formerly Emmanuel School of Religion) is the graduate theological seminary of Milligan College. The school is located near Johnson
City, Tennessee, United States in Elizabethton, Tennessee city limits and in the community of Milligan. The seminary was founded in 1965 as an freestanding
institution, though closely related to Milligan College, but became one of the graduate schools of the college in July 2015. It was founded by church leaders
and scholars within the Christian churches and churches of Christ and the Christian Church (Disciples of Christ) who recognized the need for a seminary rooted
in the heritage of the Stone-Campbell wing of the Reformed tradition while still engaging in theological preparation for ministers. The seminary's campus is
located on a hill overlooking the Appalachian Mountains of northeast Tennessee.
</item 31>

<item 32>
Missouri Western State University
Missouri Western State University was founded in 1915 as a two-year institution called St. Joseph Junior College and held courses in the original location of
Central High School at 13th and Patee. In 1933 when Central High School moved to its current location the junior college relocated to the Robidoux Polytechnic
High School building at 10th Street between Edmond and Charles. In 1917 it adopted the Griffon as its mascot.
</item 32>

<item 33>
Texas A&M University
Texas A&M University (Texas A&M, TAMU / ˈtæmuː /, or A&M) is a coeducational public research university in College Station, Texas, United States. It is a state
university and is a member of the Texas A&M University System. The Texas A&M system endowment is one of the 10 biggest in the nation. Texas A&M's student body
is the largest in Texas and one of the largest in the United States. Texas A&M's designation as a land, sea, and space grant institution -- the only university
in Texas to hold all three designations -- reflects a range of research with ongoing projects funded by organizations such as the National Aeronautics and Space
Administration (NASA), the National Institutes of Health, the National Science Foundation, and the Office of Naval Research. In 2001, Texas A&M was inducted as
a member of the Association of American Universities. The school's students, alumni -- over 450,000 strong -- and sports teams are known as Aggies. The Texas
A&M Aggies athletes compete in 18 varsity sports as a member of the Southeastern Conference.
</item 33>

<item 34>
Gaylord High School
Gaylord High School is located in Gaylord, Michigan, United States. It is the fifth-largest high school in the Big North Athletic Conference, serving
approximately 1019 students in grades 9-12. This classifies it as a "Class A" high school. GHS is part of Gaylord Community Schools. Its location places it in
the MHSAA's Big North Conference and the MSBOA's District II. GHS employs 53 teachers. , the Principal is Chris Hodges.
</item 34>

<item 35>
Ashland Community High School
Ashland Community High School was located in Ashland, Maine, USA. It was part of Maine School Administrative District 32, or MSAD 32, which serves Ashland,
Garfield Plantation, Masardis, Oxbow, Portage Lake and Sheridan, Maine. There was a student population of 200 in school grades 7–12, with eighteen faculty
members as well as administrators, a counselor and three support personnel. The school had achieved accredited status with the New England Association of
Schools and Colleges.
</item 35>

<item 36>
Eureka Springs High School
Eureka Springs High School is a public secondary school for students in grades nine through twelve located in Eureka Springs, Arkansas, United States. It is one
of three public high schools located in Carroll County and the sole high school administered by the Eureka Springs School District.
</item 36>

<item 37>
Pelham High School (Georgia)
Pelham High School is a public high school located in Pelham, Georgia, United States. The school serves grades 9-12 in the Pelham City School District.
</item 37>

<item 38>
North Carolina
Elementary and secondary public schools are overseen by the North Carolina Department of Public Instruction. The North Carolina Superintendent of Public
Instruction is the secretary of the North Carolina State Board of Education, but the board, rather than the superintendent, holds most of the legal authority
for making public education policy. In 2009, the board's chairman also became the "chief executive officer" for the state's school system. North Carolina has
115 public school systems, each of which is overseen by a local school board. A county may have one or more systems within it. The largest school systems in
North Carolina are the Wake County Public School System, Charlotte-Mecklenburg Schools, Guilford County Schools, Winston-Salem/Forsyth County Schools, and
Cumberland County Schools. In total there are 2,425 public schools in the state, including 99 charter schools. North Carolina Schools were segregated until the
Brown v. Board of Education trial and the release of the Pearsall Plan.
</item 38>

<item 39>
Oklahoma City
There are numerous community and international newspapers locally that cater to the city's ethnic mosaic; such as The Black Chronicle, headquartered in the
Eastside, the OK VIETIMES and Oklahoma Chinese Times, located in Asia District, and various Hispanic community publications. The Campus is the student newspaper
at Oklahoma City University. Gay publications include The Gayly Oklahoman.
</item 39>

<item 40>
Ernest G. McClain
Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for
his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical
texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian
Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries.
McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic,
music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and
Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides
much of the missing mathematical detail for what scholars often call the Music of the Spheres.
</item 40>

<item 41>
McCormick Row House District
The McCormick Row House District is a group of houses located in the Lincoln Park community area in Chicago, Illinois, USA. It sits between East and West parts
of DePaul University's Lincoln Park Campus and is independent from the school. They were built between 1884 and 1889 and used by the McCormick Theological
Seminary to gain rental income. They were designed in the Queen Anne Style by the A. M. F. Colton and Son architects and joined the list of Chicago Landmarks
May 4, 1971. The McCormick Row House District also lies within the boundaries of the Sheffield Historic District.
</item 41>

<item 42>
Cuyamaca Outdoor School
Opened in 1946, Cuyamaca Outdoor School, the first Outdoor School in California and the only Outdoor School in San Diego County that is certified by ROSS
(Residential Outdoor Science Schools) and COSA (California Outdoor Schools Administration), is owned by San Diego County Office of Education and located in the
Cuyamaca Rancho State Park and Cleveland National Forest in Descanso, California. During the school year students, generally 6th graders, come to learn subjects
related to outdoor education, staying between four and five days. On campus there are several dormitory facilities, a dining hall, multipurpose room, activity
building and infirmary. The construction of several new buildings on campus has been "certified gold" by the U.S. Green Building Council.
</item 42>

<item 43>
Friends School Mullica Hill
Friends School Mullica Hill is accredited by the Middle States Association of Colleges and Schools, Commission on Elementary Schools, and is a member of the
National Association of Independent Schools, the Association of Delaware Valley Independent Schools and the New Jersey Association of Independent Schools.
</item 43>

<item 44>
Kimbrough Memorial Stadium
Kimbrough Memorial Stadium is a stadium in Canyon, Texas. It is owned by Canyon Independent School District, and is primarily primarily used for American
football. It is the home stadium for Canyon High School and Randall High School of Canyon Independent School District, and is the former home of West Texas A&M
University. The stadium holds 20,000 people and was built in 1959. It was originally called Buffalo Bowl on Canyon Hill but was renamed Kimbrough Memorial
Stadium in 1971 in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
</item 44>

<item 45>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 45>

<item 46>
Robert Khayat
Robert Conrad "Bob" Khayat (born April 18, 1938) was the 15th Chancellor of the University of Mississippi. He was appointed in 1995. Khayat, a former student of
the University of Mississippi, is the only Chancellor of the university to be a member of the Student Hall of Fame there. He has B.A. and J.D. degrees from the
University of Mississippi and a LL.M. degree from Yale University.
</item 46>

<item 47>
Vern McGrew
McGrew undertook post-graduate study at the University of Texas and later the University of Texas Law School. He signed up for military service from 1954 to
1956. He did not take part in athletics in his later life and instead used his studies to gain a placement at Humble Oil, at which he spent 30 years of his
working life. He retired in the 1980s and lived until the age of 82. He died at Methodist Hospital in Houston.
</item 47>

<item 48>
Franklinton Elementary School (North Carolina)
Franklinton Elementary School is a public school for primary education located in Franklinton, North Carolina, United States. The multi-building complex was
originally known as B.F. Person-Albion High School, which had educated African-American students, before schools were fully integrated in 1969. This school
currently serves pre-kindergarten through 5th grade for students residing in the Franklinton area.
</item 48>

<item 49>
Benjamin Franklin Bailey
A native of Sheridan, Michigan, Benjamin Franklin Bailey studied electrical engineering at the University of Michigan and later held the positions of chief
engineer of the Fairbanks Morse Electrical Manufacturing Company and Howell Electrical Motor Company, director of Bailey Electrical Company, and vice-president
and director of the Fremont Motor Corporation.
</item 49>

<item 50>
McCauley Mountain (Pennsylvania)
McCauley Mountain (also known as McAuley Mountain or McCauley's Mountain) is a mountain in Columbia County, Pennsylvania, in the United States. Its official
elevation is above sea level. The mountain is a synclinal mountain. Main rock formations on and near it include the Mauch Chunk Formation and the Pottsville
Formation. There are also coal deposits on it. The coal deposits were discovered in 1826 and mining of them began in the 1850s. However, coal mining on the east
side of the mountain proved to be a commercial failure. There are a number of ponds on the mountain, some of which were created during the mining. However,
others are natural vernal pools. Some of the ponds are surrounded by hemlocks and deciduous trees. Major streams near the mountain include Scotch Run, Beaver
Run, and Catawissa Creek. The mountain is named after Alexander McCauley, who settled there in 1774.
</item 50>

<item 51>
Werner Erhard and Associates
Werner Erhard and Associates, also known as WE&A or as WEA, operated as a commercial entity from February 1981 until early 1991. It replaced Erhard Seminars
Training, Inc. as the vehicle for delivering the "est" training, and offered what some people refer to as personal and professional development programs.
Initially WE&A marketed and staged the "est" training (in the form of the "est" seminars and workshops), but in 1984 the est Training was replaced by a more
modern, briefer, rigorous and philosophical program based on Werner Erhard's teachings called "The Forum".
</item 51>

<item 52>
Crawford High School (Texas)
Crawford High School is a 2A high school located in Crawford, Texas (USA). It is part of the Crawford Independent School District located in northwestern
McLennan County. In 2011, the school was rated "Recognized" by the Texas Education Agency.
</item 52>

<item 53>
Fullerton Union High School
Fullerton Union High School is a public high school located in the Orange County, California city of Fullerton, United States operated by the Fullerton Joint
Union High School District.
</item 53>

<item 54>
Glenn Chadbourne
Glenn Chadbourne attended Lincoln Academy before continuing his education at The Portland School of Art. He also attended the University of Maine at Augusta, as
well as the University of Southern Maine.
</item 54>

<item 55>
Aerotech Consumer Aerospace
The company's headquarters are located in Cedar City, Utah and its products are sold mainly through US and international dealers. They specialize in APCP mid
and high power rocket motors, as well as supplying rocket kits designed around their motors.
</item 55>

<item 56>
Service High School
Robert Service High School is a public high school in Anchorage, Alaska. It had an enrollment of 1,779 students as of August 2, 2016. Serving grades 9 through
12, the school was named for the poet Robert W. Service. Part of the Anchorage School District, the school opened in 1971 and was the last of four high schools
built by the district (its lineal predecessor, the Anchorage Independent School District) within a decade. Service High originally operated as Service-Hanshew;
as was the case common within Anchorage during that time, junior and senior high schools shared a single building. Included in the case with other junior-senior
high schools in Anchorage, a separate structure was built to educate the junior student body and referred as Hanshew Middle School in the period of the 1980s
oil glut. This is located approximately two miles west of Service along the Lake Otis Parkway. The school completed a partial renovation in 2005. The official
school colors are green and gold, and its mascot is the cougar. Service High School's current principal is Frank Hauser.
</item 56>

<item 57>
Ben Shuldiner
Shuldiner (b. April 19, 1977) was raised in New York, though his family moved considerably when he was a child due to his father Joseph Shuldiner's involvement
in the movement to improve public housing (Joseph Shuldiner eventually became an undersecretary of housing in the Clinton Administration). When Ben Shuldiner
attended Harvard University as an undergraduate, he became involved in labor activism and was selected to join the inaugural class of the AFL-CIO’s Union
Summer, where he worked organizing day care workers in urban Chicago. On campus, he co-founded Harvard’s Progressive Student Labor Movement to fight for living
wages for university employees and also served as a sports writer for The Harvard Crimson. In addition to his primary study of History of Science, he took
graduate-level education courses to earn his teaching credentials and graduated Magna Cum Laude in 1999.
</item 57>

<item 58>
Helmut Schmidt University
The Helmut Schmidt University (), located in Hamburg, Germany, is a German military educational establishment that was founded in 1973 at the initiative of the
then-Federal Minister of Defence, Helmut Schmidt. Originally known as the "University of the Bundeswehr Hamburg" ("Universität der Bundeswehr"), its complete
official name today is "Helmut-Schmidt-Universität/Universität der Bundeswehr Hamburg". Teaching first started in Autumn of 1973. It is one of two universities
that were established by the Bundeswehr to train and educate its future and existing officers.
</item 58>

<item 59>
James T. Schleifer
James Thomas Schleifer is an American historian, and emeritus Dean of the Mother Irene Gill Memorial Library, and professor at the College of New Rochelle.
</item 59>

<item 60>
Big Jim McLain
Big Jim McLain is a 1952 political thriller film starring John Wayne and James Arness as HUAC investigators hunting down communists in the post-war Hawaii
organized labor scene. Edward Ludwig directed.
</item 60>

<item 61>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 61>

<item 62>
J. Mark Scearce
J. Mark Scearce was born in Edina, Missouri and grew up in neighboring Kirksville. There he graduated high school in 1979, and attended Northeast Missouri State
University (now Truman State), graduating in 1983. At NMSU he triple-majored in music theory, horn performance, and philosophy & religion.
</item 62>

<item 63>
Emergency Management Institute
The Emergency Management Institute (EMI) of the United States Federal Emergency Management Agency serves as the national focal point for the development and
delivery of emergency management training to enhance the capabilities of state, territorial, local, and tribal government officials; volunteer organizations;
FEMA's disaster workforce; other Federal agencies; and the public and private sectors to minimize the impact of disasters and emergencies on the American
public. EMI curricula are structured to meet the needs of this diverse audience with an emphasis on separate organizations working together in all-hazards
emergencies to save lives and protect property. Particular emphasis is placed on governing doctrine such as the National Response Framework (NRF), National
Incident Management System (NIMS), and the National Preparedness Guidelines. EMI is fully accredited by the International Association for Continuing Education
and Training (IACET) and the American Council on Education (ACE). The instruction is based upon the principles of Emergency Management and instructional systems
design, which create a framework within whole communities to reduce vulnerability to hazards and to cope with disasters.
</item 63>

<item 64>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 64>

<item 65>
Bob McNair
Robert C. McNair (born 1937) is an American businessman, philanthropist, and the owner of the Houston Texans of the National Football League (NFL).
</item 65>

<item 66>
Paul McClain
Paul McClain is a fictional character from the Australian soap opera "Neighbours", played by Jansen Spencer. Paul made his first appearance on 4 November 1997.
Paul departed on 11 December 2001. In 2005, Paul made a cameo in Annalise Hartman's documentary about Ramsay Street.
</item 66>

<item 67>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 67>

<item 68>
Wes Schulmerich
Edward Wesley Schulmerich (August 21, 1901 – June 26, 1985) was an American Major League Baseball player from the state of Oregon. A native of the state, he
played baseball and football at what is now Oregon State University where he participated in three sports. On the football team, he played three positions and
earned the nickname of Ironhorse and all-conference honors. In baseball, he was a right-handed outfielder and after leaving school started his professional
career in the minor leagues. Schulmerich then became the first player from the school to make it to the Major Leagues, playing for three teams in the early
1930s. He is a member of the Oregon State University Sports Hall of Fame and the Oregon Sports Hall of Fame.
</item 68>

<item 69>
Wichita Northeast Magnet High School
Wichita Northeast Magnet High School, known locally as Northeast, is a magnet high school for the Wichita School District and is located in Bel Aire, Kansas,
United States. Wichita Northeast Magnet High School was the first magnet high school in Kansas. The magnet areas at Northeast include visual arts, science, and
law. Students are also exposed to mathematics and language arts. Since it is a magnet school, there is no district boundary placed by the school district,
meaning any high school age student within the Wichita city limits, can attend the school without requiring a special transfer, they still, however, are
required to apply for the school, then students are selected at random to attend.
</item 69>

<item 70>
McNary High School
McNary High School is a public high school located in Keizer, Oregon, United States. It is named for Charles L. McNary, a U.S. Senator who was from the Keizer
area.
</item 70>

<item 71>
J. David Irwin
J. David Irwin (born August 9, 1939 in Minneapolis, Minnesota) is an American engineering educator and author of popular textbooks in electrical engineering and
related areas. He is the Earle C. Williams Eminent Scholar and former Electrical and Computer Engineering Department Head at Auburn University. Irwin is one of
the longest serving Department Heads of Electrical and Computer Engineering (ECE) in the world, having been appointed to lead the (then Electrical Engineering)
Department at Auburn in 1973. He had also served as President of the ECE honor society Eta Kappa Nu; President of the US National Electrical Engineering
Department Head Association; and President of two IEEE technical societies, on Industrial Electronics and on Education.
</item 71>

<item 72>
Ernest P. Worrell
Ernest P. Worrell is a fictional character portrayed by American actor Jim Varney in a series of television commercials, primarily shot on digital video (a
novelty at the time), and later in a television series (Hey Vern, It's Ernest!) as well as a series of feature films. Ernest was created by the Nashville
advertising agency Carden & Cherry and was used in various local television ad campaigns. The only national products he promoted were The Coca - Cola Company's
sodas, Chex, and Taco John's. The first Ernest commercial, filmed in 1980, advertised an appearance by the Dallas Cowboys Cheerleaders at Beech Bend Park, an
amusement park near Bowling Green, Kentucky. The format of the commercials seldom varied.
</item 72>

<item 73>
Jerald Posman
Jerald Posman is Vice President for Administration and Finance at the City College of New York, a senior college of the City University of New York. Prior to
that, he served most recently as Senior Vice President and COO for six and a half years at York College, City University of New York. He received his
undergraduate degree in English Literature from the City College of New York and MBA from the Harvard Business School, Harvard University.
</item 73>

<item 74>
Brantley York
Richard Brantley York (January 3, 1805 – October 7, 1891) was a Methodist minister and educator best known for founding and serving as president of the
institution that would become Duke University, Union Institute Academy in Randolph County, North Carolina. Overall, York founded six schools.
</item 74>

<item 75>
Gerald Koocher
Gerald Koocher earned an undergraduate degree in psychology from Boston University in 1968. He completed a master's degree (1970) and Ph.D. (1972) in clinical
psychology from the University of Missouri. He worked full-time at Boston's Children's Hospital from 1971 to 2001, ultimately serving as chief of psychology.
While at Boston Children's, he was an associate professor at Harvard Medical School. In June 2001 he became a professor and dean of the School of Nursing and
Health Sciences at Simmons College in Boston. He later served as associate provost at Simmons, while continuing part-time service at Boston Children's Hospital
and Harvard Medical School. He began serving as dean of the College of Science and Health at DePaul University on July 1, 2013. In September, 2018 he began
serving as Provost and Senior Vice President for Academic Affairs at Quincy College.
https://www.patriotledger.com/news/20180717/quincy-college-hires-first-ever-provost
</item 75>

<item 76>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 76>

<item 77>
Goodrich Corporation
The Goodrich Corporation, formerly the B.F. Goodrich Company, was an American aerospace manufacturing company based in Charlotte, North Carolina. Founded in
Akron, Ohio in 1870 as Goodrich, Tew & Co. by Dr. Benjamin Franklin Goodrich. The company name was changed to the ``B.F. Goodrich Company ''in 1880, to
BFGoodrich in the 1980s, and to`` Goodrich Corporation'' in 2001.
</item 77>

<item 78>
Herbert Henry Dow High School
Herbert Henry Dow High School is a public high school located in Midland, Michigan. The school, a part of Midland Public Schools, is a National Blue Ribbon
School of Excellence and in 2008 was named one of the top 20 High Schools in Michigan in a study commissioned by US News & World Report.
</item 78>

<item 79>
William A. Gahl
William A. Gahl is the current Clinical Director of the National Human Genome Research Institute at the NIH main campus in Bethesda, MD.
</item 79>

<item 80>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 80>

<item 81>
Farragut High School
Farragut High School, located at 11237 Kingston Pike, serves as a high school in Farragut, a suburb of Knoxville, Tennessee. Knox County Schools, the unified
Knox County, Tennessee school district, operates the school.
</item 81>

<item 82>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 82>

<item 83>
Alpena Power Company
Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and
the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
</item 83>

<item 84>
Lorain City School District
The Lorain City School District is a public school district serving the city of Lorain, Ohio, which is located 25 miles west of Cleveland. The district is the
tenth largest urban school district in the State of Ohio.
</item 84>

<item 85>
Fort Washita
Fort Washita is the former United States military post and National Historic Landmark located in Durant, Oklahoma on SH 199. Established in 1842 by General
(later President) Zachary Taylor to protect citizens of the Choctaw and Chickasaw Nations from the Plains Indians it was later abandoned by Federal forces at
the beginning of the American Civil War. Confederate troops held the post until the end of the war when they burned the remaining structures. It was never
reoccupied by the United States military. After years in private hands the Oklahoma Historical Society bought the fort grounds in 1962 and restored the site.
Today the Fort Washita Historic Site and Museum is a tourist attraction and hosts several events throughout the year.
</item 85>

<item 86>
Emergency Management Institute
EMI develops courses and implements training delivery systems to include residential onsite training; offsite delivery in partnership with Emergency Management
training systems, colleges, and universities; and technology-based mediums to conduct individual training courses for Emergency Management and Response
personnel across the United States.
</item 86>

<item 87>
Valley City State University
Valley City State University (VCSU) is an institution of higher learning in Valley City, North Dakota, United States, part of the eleven-member North Dakota
University System.
</item 87>

<item 88>
Medical College of Georgia
The Medical College of Georgia (often referred to as MCG) is the flagship medical school of the University System of Georgia, the state's only public medical
school, and one of the top 10 largest medical schools in the United States. Established in 1828 as the Medical Academy of Georgia, MCG is the oldest and
founding school of Augusta University. It is the third - oldest medical school in the Southeast and the 13th oldest in the nation. With 22 departments, it
offers both a Doctor of Medicine (MD) as well as MD - PhD, MD - MPH, and MD - MBA degrees. Its ranking in research is # 83, and its ranking in primary care is
Not Published.
</item 88>

<item 89>
Early College High School (Salem, Oregon)
Early College High School is a high school in Salem, Oregon, United States that allows high school students to pursue college education early, similar to dual
enrollment programs. When the students begin their junior year they enter cohort 2, which means that they are starting half college classes and half high school
classes. By the time the student is in their senior year they are expected to be in cohort 3 (taking all college classes). Early College High School is located
on the campus of Chemeketa Community College.
</item 89>

<item 90>
Oklahoma City
Oklahoma City is the annual host of the Big 12 Baseball Tournament, the World Cup of Softball, and the annual NCAA Women's College World Series. The city has
held the 2005 NCAA Men's Basketball First and Second round and hosted the Big 12 Men's and Women's Basketball Tournaments in 2007 and 2009. The major
universities in the area – University of Oklahoma, Oklahoma City University, and Oklahoma State University – often schedule major basketball games and other
sporting events at Chesapeake Energy Arena and Chickasaw Bricktown Ballpark, although most home games are played at their campus stadiums.
</item 90>

<item 91>
Brite Divinity School
Brite Divinity School is affiliated with and located at Texas Christian University. It is also affiliated with the Christian Church (Disciples of Christ). Along
with being accredited by the Christian Church (Disciples of Christ), Brite is approved by the University Senate of the United Methodist Church and receives
support for its Baptist Studies program from the Cooperative Baptist Fellowship. About thirty different denominations are represented in the student body of
Brite, with the largest two usually being members of the Disciples of Christ and the United Methodist Churches. The current 20 full-time faculty members
represent several different denominations.
</item 91>

<item 92>
Washington University in St. Louis
Washington University's North Campus and West Campus principally house administrative functions that are not student focused. North Campus lies in St. Louis
City near the Delmar Loop. The University acquired the building and adjacent property in 2004, formerly home to the Angelica Uniform Factory. Several University
administrative departments are located at the North Campus location, including offices for Quadrangle Housing, Accounting and Treasury Services, Parking and
Transportation Services, Army ROTC, and Network Technology Services. The North Campus location also provides off-site storage space for the Performing Arts
Department. Renovations are still ongoing; recent additions to the North Campus space include a small eatery operated by Bon Appétit Management Company, the
University's on-campus food provider, completed during spring semester 2007, as well as the Family Learning Center, operated by Bright Horizons and opened in
September 2010.
</item 92>

<item 93>
Crestwood High School (Georgia)
Crestwood High School, on Colonel Drive (Dunwoody, Georgia, United States) in what is now known as Sandy Springs, opened in the Fall of 1972 to relieve
overcrowding at nearby Roswell High School and North Springs High School.
</item 93>

<item 94>
Oklahoma City
Oklahoma City Community College in south Oklahoma City is the second-largest community college in the state. Rose State College is located east of Oklahoma City
in suburban Midwest City. Oklahoma State University–Oklahoma City is located in the "Furniture District" on the Westside. Northeast of the city is Langston
University, the state's historically black college (HBCU). Langston also has an urban campus in the eastside section of the city. Southern Nazarene University,
which was founded by the Church of the Nazarene, is a university located in suburban Bethany, which is surrounded by the Oklahoma City city limits.
</item 94>

<item 95>
Maquoketa Community High School
Maquoketa Community High School is a public high school in Maquoketa, Iowa, United States. It is located at 600 Washington, Maquoketa, Iowa.
</item 95>

<item 96>
Monmouth-Roseville High School
Monmouth-Roseville High School, or MRHS, is a public four-year high school located at 325 West 1st Avenue in Monmouth, Illinois, a city of Warren County,
Illinois, in the Midwestern United States. MRHS is part of Monmouth-Roseville Community Unit School District 238, which also includes Monmouth-Roseville Junior
High School, Central Intermediate School, Harding Primary School, and Lincoln Early Childhood School. The campus is located in Monmouth, IL, 17 miles west of
Galesburg, Illinois, and serves a mixed city, village, and rural residential community. The school is in the Galesburg micropolitan statistical area which
includes all of Knox and Warren counties. The school is located less than 1 mile from Monmouth College.
</item 96>

<item 97>
Redan High School
Redan High School is a public secondary school of the DeKalb County School District located in unincorporated DeKalb County, Georgia, United States. The school
is south of the city of Stone Mountain.
</item 97>

<item 98>
Simon Blackburn
He retired as the professor of philosophy at the University of Cambridge in 2011, but remains a distinguished research professor of philosophy at the University
of North Carolina at Chapel Hill, teaching every fall semester. He is also a Fellow of Trinity College, Cambridge, and a member of the professoriate of New
College of the Humanities. He was previously a Fellow of Pembroke College, Oxford and has also taught full-time at the University of North Carolina as an Edna
J. Koury Professor. He is a former president of the Aristotelian Society, having served the 2009–2010 term. He was elected a Fellow of the British Academy in
2002 and a Foreign Honorary Fellow of the American Academy of Arts & Sciences in 2008.
</item 98>

<item 99>
Mount Olive, Bradley County, Arkansas
Mount Olive is an unincorporated community in Bradley County, Arkansas, United States. It is the location of (or is the nearest community to) Mt. Olive
Rosenwald School, which is located on Bradley Rd. 45 and is listed on the National Register of Historic Places.
</item 99>

<item 100>
Clay Hill, Alabama
Clay Hill, also spelled Clayhill, is an unincorporated community in Marengo County, Alabama, United States. Clay Hill was established prior to the American
Civil War. It had a post office at one time, but it no longer exists.
</item 100>
=== END ITEM id=0e948d9d1030fa10 ===
