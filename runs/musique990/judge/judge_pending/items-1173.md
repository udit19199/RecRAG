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

=== ITEM id=91a8bc24aa87c091 ===
Gold sentences and facts:
Sentence 0: William A. Gahl is the current Clinical Director of the National Human Genome Research Institute at the NIH main campus in Bethesda, MD.
  Fact 0.0: William A. Gahl is the current Clinical Director of the National Human Genome Research Institute.
  Fact 0.1: The National Human Genome Research Institute is at the NIH main campus in Bethesda, MD.
Sentence 1: The Office of Science Education (OSE) of the United States National Institutes of Health plans, develops, and coordinates a comprehensive science education program to strengthen and enhance efforts of the NIH to attract young people to biomedical and behavioral science careers and to improve science literacy in both adults and children.
  Fact 1.0: The Office of Science Education (OSE) is part of the United States National Institutes of Health.
  Fact 1.1: The OSE plans a comprehensive science education program.
  Fact 1.2: The OSE develops a comprehensive science education program.
  Fact 1.3: The OSE coordinates a comprehensive science education program.
  Fact 1.4: The science education program strengthens and enhances efforts of the NIH to attract young people to biomedical and behavioral science careers.
  Fact 1.5: The science education program aims to improve science literacy in both adults and children.

Retrieved items:
<item 1>
Office of Science Education
The Office of Science Education (OSE) of the United States National Institutes of Health plans, develops, and coordinates a comprehensive science education
program to strengthen and enhance efforts of the NIH to attract young people to biomedical and behavioral science careers and to improve science literacy in
both adults and children.
</item 1>

<item 2>
United States Society for Education through Art
The United States Society for Education through Art (USSEA) is an American national association whose members work in curriculum development, teaching and
research related to art education and cultural differences, and who share interests in art educational content and strategies which promote tolerance and
appreciation of the arts of non-mainstream cultural peoples. The mission of the society is to promote greater understanding and respect for learners from all
ethnic, minority, and socio-cultural backgrounds through research, art curricula, instruction, and practices that are inclusive and culturally sensitive.
</item 2>

<item 3>
William A. Gahl
William A. Gahl is the current Clinical Director of the National Human Genome Research Institute at the NIH main campus in Bethesda, MD.
</item 3>

<item 4>
HOSA (organization)
HOSA - Future Health Professionals, formerly known as Health Occupations Students of America (HOSA), is a national career and technical student organization
endorsed by the U.S. Department of Education and the Health Science Technology Education Division of ACTE. HOSA is composed of middle school, secondary, and
post secondary / collegiate students, along with professional, alumni, and honorary members. It is headquartered in Southlake, Texas, and is the largest student
organization which prepares students to enter the healthcare field.
</item 4>

<item 5>
United States Department of Health and Human Services
The Department of Health, Education, and Welfare was renamed the Department of Health and Human Services (HHS) in 1979, when its education functions were
transferred to the newly created United States Department of Education under the Department of Education Organization Act. HHS was left in charge of the Social
Security Administration, agencies constituting the Public Health Service, and Family Support Administration.
</item 5>

<item 6>
United States Olympic Training Center
The Colorado Springs OTC was the first to be built, and has been the home of the U.S. Olympic Committee since 1978. Its location on the former Ent Air Force
Base was selected for its relatively high elevation, which is often thought to improve training effectiveness. Its facilities include an Olympic - size swimming
pool, an indoor shooting range, the Olympic Training Center Velodrome, two sports centers housing numerous gymnasiums and weight rooms, and a sports science
laboratory, in addition to an athlete center and dining hall, several dormitories, a visitors' center, and the offices of both the USOC and U.S. Paralympics.
</item 6>

<item 7>
Office of Innovation and Improvement
The Office of Innovation and Improvement (OII) is responsible for managing innovation grants and policy for the United States Department of Education.
</item 7>

<item 8>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 8>

<item 9>
Schmidt Ocean Institute
The Schmidt Ocean Institute is a non-profit private foundation focused on oceanography, founded in March 2009 by Eric Schmidt and Wendy Schmidt. The Institute’s
goal is to advance ocean exploration, discovery, and knowledge using technological advances, data-rich observation and analysis, and open sharing of
information.
</item 9>

<item 10>
Ministry of Education, Science and Technology (Nepal)
The Ministry of Education, Science and Technology (Nepali: शिक्षा, विज्ञान तथा प्रविधि मन्त्रालय) is a governmental body of Nepal responsible for the overall
development of education in Nepal. The ministry is responsible for formulating educational policies and plans and managing and implementing them across the
country through the institutions under it. In 2018, under the second Oli cabinet, the portfolio of the ministry was enlarged and the portfolios of Science and
Technology were added to the then Ministry of Education, while the Ministry of Science and Technology was discontinued. The current minister of Education,
Science and Technology is Giriraj Mani Pokharel, who has already had this post in the first Oli cabinet in 2015.
</item 10>
=== END ITEM id=91a8bc24aa87c091 ===

=== ITEM id=43fdc86e578574c1 ===
Gold sentences and facts:
Sentence 0: Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi (97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
  Fact 0.0: Tucson is a city and the county seat of Pima County, Arizona, United States.
  Fact 0.1: Tucson is home to the University of Arizona.
  Fact 0.2: The 2010 United States Census put the population of Tucson at 520,116.
  Fact 0.3: The 2013 estimated population of the entire Tucson metropolitan statistical area was 996,544.
  Fact 0.4: The Tucson metropolitan statistical area forms part of the larger Tucson-Nogales combined statistical area.
  Fact 0.5: The Tucson-Nogales combined statistical area had a total population of 980,263 as of the 2010 Census.
  Fact 0.6: Tucson is the second-largest populated city in Arizona, behind Phoenix.
  Fact 0.7: Phoenix and Tucson both anchor the Arizona Sun Corridor.
  Fact 0.8: Tucson is located 108 miles (174 km) southeast of Phoenix.
  Fact 0.9: Tucson is located 60 mi (97 km) north of the U.S.-Mexico border.
  Fact 0.10: Tucson is the 33rd largest city in the United States.
  Fact 0.11: Tucson is the 59th largest metropolitan area in the United States.
  Fact 0.12: Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems.
  Fact 0.13: Tucson has the nickname Optics Valley.
Sentence 1: The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010 census.
  Fact 1.0: The City of Yuma is a Home Rule Municipality.
  Fact 1.1: The City of Yuma is the most populous city in Yuma County, Colorado, United States.
  Fact 1.2: The population of the City of Yuma was 3,524 at the 2010 census.
Sentence 2: The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch Library in downtown Yuma.
  Fact 2.0: The Yuma County Library District serves the population of Yuma County, Arizona.
  Fact 2.1: The Yuma County Library District consists of the nearly 80,000 square foot Main Library located in Yuma.
  Fact 2.2: The Yuma County Library District has branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll.
  Fact 2.3: The first Yuma Library was a Carnegie library.
  Fact 2.4: The first Yuma Library opened February 24, 1921.
  Fact 2.5: The first Yuma Library opened with 1,053 volumes and seating for 20 persons.
  Fact 2.6: The Yuma Carnegie Library is located in Sunset Park.
  Fact 2.7: The Yuma Carnegie Library underwent several expansions and renovations over the years.
  Fact 2.8: The Yuma Carnegie Library underwent a $4.2 million renovation completed in 2009.
  Fact 2.9: The Yuma Carnegie Library still operates today as the Heritage Branch Library in downtown Yuma.
Sentence 3: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 3.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 3.1: The revived race was held on Saturday night under the lights.
  Fact 3.2: Phoenix is a long-considered popular Indy car track.
  Fact 3.3: Phoenix has a rich history of open wheel races.
  Fact 3.4: Phoenix had a spectacular crash involving Johnny Rutherford in 1980.
  Fact 3.5: Phoenix had the final career victory for Indy legend Mario Andretti in 1993.

Retrieved items:
<item 1>
Jeff Altenburg
Jeff Altenburg is a professional race car driver born in the USA. He has won sixteen national championships in both amateur and professional racing.
</item 1>

<item 2>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 2>

<item 3>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 3>

<item 4>
Second City derby
815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final
27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
</item 4>

<item 5>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 5>

<item 6>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 6>

<item 7>
1967 Italian Grand Prix
This race is considered one of Jim Clark's greatest performances in Formula One. He led the race until lap 12 when he picked up a puncture and lost an entire
lap. He then spent the next 48 laps recovering through the field, taking the lead on lap 60, and pulled away. But on the final lap, a faulty fuel pump allowed
Jack Brabham and Surtees to pass the Scotsman and finish first and second, with Surtees ahead by less than a car length at the line. This was the second victory
for the Honda F1 team, and the last for the factory team until Jenson Button won the 2006 Hungarian Grand Prix. Some fans and journalists still consider this
race to be, in terms of race action and excitement, the greatest Grand Prix of all time.
</item 7>

<item 8>
Elmer George
Elmer George was married to Mari Hulman George, daughter of Tony Hulman, owner of the Indianapolis Motor Speedway. Elmer and Mari had three daughters and one
son, Tony George, founder of the Indy Racing League, and Ex-CEO of the Indianapolis Motor Speedway. Elmer had two children from a previous marriage, Joseph F.
George and Carolyn Coffey.
</item 8>

<item 9>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 9>

<item 10>
Yuma County Library District
The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main
Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie
library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions
and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch
Library in downtown Yuma.
</item 10>

<item 11>
Gadsden, Arizona
Gadsden is a census-designated place (CDP) in Yuma County, Arizona, United States. The population was 953 at the 2000 census. It is part of the Yuma
Metropolitan Statistical Area.
</item 11>

<item 12>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 12>

<item 13>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 13>

<item 14>
Summit, Arizona
Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
</item 14>

<item 15>
Jeffrey Peterson
In 2005, Peterson was appointed to the cross-border transactions committee of the Arizona Department of Real Estate. The committee is focused on international
real estate transactions between residents of Arizona and Mexico. In the same year, he was appointed as the chairman of the Technology Subcommittee of the 2006
Executive Bond Committee, by Phoenix Mayor Phil Gordon. The $850 million bond initiative was approved by voters in March 2006. He also financially supported the
March 25, 2006, and April 10, 2006, reform marches organized by immigrants and he was a co-host at a June 1, 2006, fundraiser for Arizona Senatorial candidate
Jim Pederson, featuring former president, Bill Clinton. Jeffrey held a fundraiser at his residence for Barack Obama featuring Democratic National Committee
Chairman Howard Dean and actress Scarlett Johansson on August 21, 2008. Peterson was named as a co-host at an October 19, 2016 fundraising event for Democratic
candidate Hillary Clinton featuring Chelsea Clinton at a private residence in Phoenix.In 2013, Peterson was appointed to the Board of Directors of the U.S.
Philippines Society, a Washington, D.C.
</item 15>

<item 16>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
</item 16>

<item 17>
San Diego
0.5% Pacific Islander (0.2% Guamanian, 0.1% Samoan, 0.1% Native Hawaiian), 12.3% from other races, and 5.1% from two or more races. The ethnic makeup of the
city was 28.8% Hispanic or Latino (of any race); 24.9% of the total population were Mexican American, and 0.6% were Puerto Rican.
</item 17>

<item 18>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 18>

<item 19>
Daytona International Speedway
On January 22, 2013, the track unveiled artist depictions of a renovated speedway. On July 5, 2013, ground was broken on the project that removed backstretch
seating and completely redevelop the frontstretch seating. The renovation to the speedway was constructed by Design - Builder Barton Malow Company in
partnership with Rossetti Architects. The project, named ``Daytona Rising '', was completed in January 2016, and cost US $400 million, placing emphasis on
improving fan experience with five expanded and redesigned fan entrances (called`` injectors''), as well as wider and more comfortable seating with more
restrooms and concession stands. After the renovations were completed, the track's grandstands include 101,000 permanent seats with the ability to increase
permanent seating to 125,000. The project was finished before the start of Speedweeks in 2016.
</item 19>

<item 20>
Central Library (Kansas City, Missouri)
The Central Library is the main library of the Kansas City Public Library system, which is located in the Library District of Downtown Kansas City, Missouri,
United States. It is situated at 14 West 10th Street, at the corner of West 10th Street and Baltimore Avenue, across Baltimore Avenue from the Kansas City Club
and up from the New York Life Building. It contains the administration of Kansas City's library system.
</item 20>

<item 21>
Yuma, Colorado
The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010
census.
</item 21>

<item 22>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 22>

<item 23>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 23>

<item 24>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 24>

<item 25>
1983 America's Cup
The 1983 America's Cup was the occasion of the first winning challenge to the New York Yacht Club, which had successfully defended the cup over a period of 132
years. An Australian syndicate representing the Royal Perth Yacht Club fielded the Australia II, skippered by John Bertrand, against defender Liberty, skippered
by Dennis Conner. Australia II won the match races to win the America's Cup, ending the longest winning streak in sporting history and ending U.S. domination of
the racing series.
</item 25>

<item 26>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 26>

<item 27>
Tucson, Arizona
By 1900, 7,531 people lived in the city. The population increased gradually to 13,913 in 1910. At about this time, the U.S. Veterans Administration had begun
construction on the present Veterans Hospital. Many veterans who had been gassed in World War I and were in need of respiratory therapy began coming to Tucson
after the war, due to the clean dry air. Over the following years the city continued to grow, with the population increasing to 20,292 in 1920 and 36,818 in
1940. In 2006 the population of Pima County, in which Tucson is located, passed one million while the City of Tucson's population was 535,000.
</item 27>

<item 28>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 28>

<item 29>
Las Cruces, New Mexico
Las Cruces, also known as ``The City of the Crosses '', is the seat of Doña Ana County, New Mexico, United States. As of the 2010 census the population was
97,618, and in 2015 the estimated population was 101,643, making it the second largest city in the state, after Albuquerque. Las Cruces is the largest city in
both Doña Ana County and southern New Mexico. The Las Cruces metropolitan area had an estimated population of 213,676 in 2014. It is the principal city of a
metropolitan statistical area which encompasses all of Doña Ana County and is part of the larger El Paso -- Las Cruces combined statistical area.
</item 29>

<item 30>
Wheatland, California
Wheatland is the second-largest city by population in Yuba County, California, United States. The population was 3,456 at the 2010 census, up from 2,275 at the
2000 census. Wheatland is located southeast of Marysville.
</item 30>

<item 31>
Eric Marcus Municipal Airport
Eric Marcus Municipal Airport is a county-owned, public-use airport in Pima County, Arizona, United States. It is located north of the central business district
of Ajo and is about southwest of Phoenix. The airport was renamed on February 11, 2006; it was formerly known as Ajo Municipal Airport.
</item 31>

<item 32>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 32>

<item 33>
Vancouver Community Library
The Vancouver Community Library is a library in Vancouver, Washington, in the United States. Part of the Fort Vancouver Regional Library District, the
83,000-square-foot library is the second largest in the Portland metropolitan area, second to the Central Library in Portland, Oregon. The library's grand
opening was held on July 17, 2011. It is a LEED Gold Certified building.
</item 33>

<item 34>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 34>

<item 35>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 35>

<item 36>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 36>

<item 37>
2008 Japanese motorcycle Grand Prix
The 2008 Japanese motorcycle Grand Prix was the fifteenth round of the 2008 MotoGP Championship. It took place on the weekend of 26–28 September 2008 at the
Twin Ring Motegi, located in Motegi, Japan.
</item 37>

<item 38>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 38>

<item 39>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 39>

<item 40>
University of Notre Dame
The library system also includes branch libraries for Architecture, Chemistry & Physics, Engineering, Law, and Mathematics as well as information centers in the
Mendoza College of Business, the Kellogg Institute for International Studies, the Joan B. Kroc Institute for International Peace Studies, and a slide library in
O'Shaughnessy Hall. A theology library was also opened in fall of 2015. Located on the first floor of Stanford Hall, it is the first branch of the library
system to be housed in a dorm room. The library system holds over three million volumes, was the single largest university library in the world upon its
completion, and remains one of the 100 largest libraries in the country.
</item 40>

<item 41>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 41>

<item 42>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 42>

<item 43>
Chihuahua (state)
The state has one city with a population exceeding one million: Ciudad Juárez. Ciudad Juárez is ranked eighth most populous city in the country and Chihuahua
City was ranked 16th most populous in Mexico. Chihuahua (along with Baja California) is the only state in Mexico to have two cities ranked in the top 20 most
populated. El Paso and Ciudad Juárez comprise one of the largest binational metropolitan areas in the world with a combined population of 2.4 million. In fact,
Ciudad Juárez is one of the fastest growing cities in the world in spite of the fact that it is "the most violent zone in the world outside of declared war
zones". For instance, a few years ago the Federal Reserve Bank of Dallas published that in Ciudad Juárez "the average annual growth over the 10-year period
1990–2000 was 5.3 percent. Juárez experienced much higher population growth than the state of Chihuahua and than Mexico as a whole".
</item 43>

<item 44>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 44>

<item 45>
1963 Mexican Grand Prix
Jim Clark dominated the race from pole position, a time that was 1.7 seconds faster than anybody else. Mexico was considered one of his most successful venues.
His fastest lap of the race eclipsed his pole time by 0.7 seconds, and he lapped the entire field except for second and third behind him. He would eventually
score a total of five pole positions, four fastest laps and three victories at the venue in his Formula One career. This was also his sixth win, his sixth
fastest lap, and his sixth pole position of the nine races completed in 1963.
</item 45>

<item 46>
Allen, Arizona
Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post
office closed and the town has been abandoned since.
</item 46>

<item 47>
Wichita City Carnegie Library Building
The Wichita City Carnegie Library Building located at 220 S. Main Street in Wichita, Kansas, Sedgwick County, Kansas, United States, is a Carnegie library built
in 1915. It was listed on the National Register of Historic Places in 1987. The two-story, limestone Beaux Arts building stands in the southwestern part of
Wichita's central business district, directly south of the old City Hall. Its façade orientation is west. The building measures approximately one hundred and
twenty-eight feet from north to south and eighty-three feet from east to west. After the completion of Wichita's present library in 1966, the Wichita City
Carnegie Library Building served as city offices and the municipal court until the Wichita Omnisphere and Science Center established its tenancy in 1976,
followed by changing tenants.
</item 47>

<item 48>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 48>

<item 49>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 49>

<item 50>
Tucson, Arizona
Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held
in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole
city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same
year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
</item 50>
=== END ITEM id=43fdc86e578574c1 ===
