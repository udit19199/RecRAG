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

=== ITEM id=6dfe94fa503cf56f ===
Gold sentences and facts:
Sentence 0: Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc. Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001 Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
  Fact 0.0: Randy Conrads attended Oregon State University.
  Fact 0.1: Randy Conrads graduated from Oregon State University in 1972 with a bachelor's degree in industrial engineering.
  Fact 0.2: Before founding Classmates Online, Inc., Conrads worked for Boeing for twenty-one years.
  Fact 0.3: Classmates.com became a very popular website.
  Fact 0.4: Conrads received many honors, including eBusiness Report's 2001 Entrepreneur of the Year.
  Fact 0.5: After he left Classmates Online, Inc., Conrads co-founded RedWeek.com.
  Fact 0.6: Conrads continues to work for RedWeek.com.
Sentence 1: Benny Beaver is the official mascot of Oregon State University and winner of the 2011 Capital One Mascot of the Year write - in campaign. The exact date of when the name was first used as the university's mascot is not known, but photographs in the school's yearbook document its use as early as the 1940s.
  Fact 1.0: Benny Beaver is the official mascot of Oregon State University.
  Fact 1.1: Benny Beaver is the winner of the 2011 Capital One Mascot of the Year write-in campaign.
  Fact 1.2: The exact date when the name was first used as the university's mascot is not known.
  Fact 1.3: Photographs in the school's yearbook document use of the name as early as the 1940s.

Retrieved items:
<item 1>
Gerald Koocher
Gerald Koocher earned an undergraduate degree in psychology from Boston University in 1968. He completed a master's degree (1970) and Ph.D. (1972) in clinical
psychology from the University of Missouri. He worked full-time at Boston's Children's Hospital from 1971 to 2001, ultimately serving as chief of psychology.
While at Boston Children's, he was an associate professor at Harvard Medical School. In June 2001 he became a professor and dean of the School of Nursing and
Health Sciences at Simmons College in Boston. He later served as associate provost at Simmons, while continuing part-time service at Boston Children's Hospital
and Harvard Medical School. He began serving as dean of the College of Science and Health at DePaul University on July 1, 2013. In September, 2018 he began
serving as Provost and Senior Vice President for Academic Affairs at Quincy College.
https://www.patriotledger.com/news/20180717/quincy-college-hires-first-ever-provost
</item 1>

<item 2>
Veterans Memorial Soccer Complex
Hoops Family Field at Veterans Memorial Soccer Complex is a 1,006-capacity soccer-specific stadium in Huntington, West Virginia where it is the home of Marshall
University's men and women soccer teams. It was built on the former site of the Veterans Memorial Fieldhouse, which was demolished in order to build the
stadium. An inaugural double-header took place on August 23, 2013. The men's team held a scrimmage against Marshall alumni from past years resulting in a 2–0
victory. The women's team faced the Campbell University Fighting Camels and won 3–0.
</item 2>

<item 3>
Ralph Morgan
Morgan attended Trinity School, Riverview Military Academy and graduated from Columbia University with a law degree. However, after almost two years'
practicing, he abandoned the world of jurisprudence for the vocation of journeyman actor, having already appeared in Columbia's annual Varsity Show. In 1905,
billed as Raphael Kuhner Wupperman, he appeared in "The Khan of Kathan", that year's variety show.
</item 3>

<item 4>
Billiken
Today, the Billiken is the official mascot of Saint Louis University and St. Louis University High School, both Jesuit institutions located in St. Louis. The
Billiken is also the official mascot of the Royal Order of Jesters, an invitation only Shriner group, affiliated with Freemasonry. The Billiken also became the
namesake of Billiken Shokai, the Japanese toy & model manufacturing company (established 1976).
</item 4>

<item 5>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 5>

<item 6>
University of Kansas
The University of Kansas (KU) is a public research university and the largest in the U.S. state of Kansas. KU branch campuses are located in the towns of
Lawrence, Wichita, Overland Park, Salina, and Kansas City, Kansas, with the main campus located in Lawrence on Mount Oread, the highest location in Lawrence.
Founded March 21, 1865, the university was opened in 1866, under a charter granted by the Kansas State Legislature in 1864 following enabling legislation passed
in 1863 under the Kansas State Constitution, adopted two years after the 1861 admission of the former Kansas Territory as the 34th state into the Union
following a very famous bloody internal civil war known as "Bleeding Kansas" during the 1850s.
</item 6>

<item 7>
James R. Rush
James Robert Rush is an American historian, writer, editor, researcher, essayist, consultant and professor. Rush studied modern Southeast Asian history at Yale
University. Rush obtained a PhD degree from Yale University in 1977. As a public historian, Rush is an expert on modern Southeast Asia. As an educator, Rush is
an associate professor of history in the School for Historical, Philosophical and Religious Studies of the College of Liberal Arts and Sciences at Arizona State
University in Tempe, Arizona. He has served as Director of Arizona State University's Program for Southeast Asian Studies and as Associate Chair of the History
Department of the university. As a consultant, Rush worked with The Asia Society, El Colegio de México, and the Rockefeller Brothers Fund. As a researcher,
Rush's most recent research in Indonesia was conducted under the Fulbright Senior Scholarship Program.
</item 7>

<item 8>
Conrad Mountains
The Conrad Mountains ( ) are a narrow chain of mountains, long, located between the Gagarin Mountains and Mount Dallmann in Queen Maud Land, Antarctica. The
Conrad Mountains are a subrange of the Orvin Mountains. With its summit at , the massive Sandeggtind Peak forms the highest point in the Conrad Mountains.
</item 8>

<item 9>
Rex Chapman
Rex Everett Chapman (born October 5, 1967) is a retired American professional basketball player. Chapman was a college standout at the University of Kentucky
and went on to play for four National Basketball Association (NBA) teams through his 12-year career in the league. He later served as the vice president of
player personnel with the Denver Nuggets.
</item 9>

<item 10>
Jim McIntyre (basketball)
Reverend James McIntyre (1927 – December 10, 2005) was an American basketball player for the University of Minnesota from 1945–46 to 1948–49. A native of
Minneapolis, Minnesota, he led Patrick Henry High School to two state championships before becoming a two-time consensus All-American at Minnesota. McIntyre is
recognized as being the University of Minnesota's first true "big man." Standing at and playing the center position, he was especially large for players of the
late 1940s era. During his career, he was a two-time First Team All-Big Ten Conference and one-time Second Team All-Big Ten selection. McIntyre scored
1,223 points and had set a then-single season Minnesota scoring record of 360 points.
</item 10>

<item 11>
Jim Cornelison
James Cornelison (born June 20, 1964) is a professional singer who sings ``The Star - Spangled Banner ''and`` O Canada'' at the beginning of home games for the
Chicago Blackhawks and he is accompanied by organist Frank Pellico. Cornelison started singing the anthem for the Blackhawks part - time in 1996; he has been
singing the national anthem for the Blackhawks full - time since 2007. He has also performed the anthem before Chicago Bears home games at Soldier Field during
the 2010 - 11 NFL playoffs, as well as the 2011 season opener against the Atlanta Falcons, which fell on the tenth anniversary of the September 11 attacks.
</item 11>

<item 12>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the mascot of The Walt Disney Company. He was created by Walt Disney and Ub Iwerks at the Walt Disney
Studios in 1928. An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey is one of the world's most recognizable
characters.
</item 12>

<item 13>
Wes Hart
Wes Hart (born September 14, 1977, in Hollister, California) is an American soccer coach, and the current head coach of the Alabama Crimson Tide women's soccer
team. Hart played six season in Major League Soccer as a defender with the Colorado Rapids and San Jose Earthquakes.
</item 13>

<item 14>
Charlotte 49ers
The Charlotte 49ers represent the NCAA Division I sports teams of the University of North Carolina at Charlotte. A founding member of Conference USA (C-USA),
Charlotte rejoined the conference in 2013 after spending eight years as a member of the Atlantic 10 Conference. Previously, Charlotte was a charter member of
the Sun Belt Conference and was a member of the Metro Conference.
</item 14>

<item 15>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 15>

<item 16>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 16>

<item 17>
Jon Hand
Jon Thomas Hand (born November 13, 1963) is a former professional American football player who was selected by the Indianapolis Colts in the 1st round (4th
overall) of the 1986 NFL Draft. A 6' 6", . defensive end from the University of Alabama, Hand played in nine NFL seasons, all with the Colts. During his playing
days in Indianapolis, he started 110 of 121 career games. Was named to Pro Football Weekly's All-Rookie Team and led the team in sacks three times in 1988,
1989, and 1991. In 1989 Jon was 7th in the AFC in sacks with 10 and in 1988 he led his team with 5 sacks.
</item 17>

<item 18>
Russell T. McCutcheon
Russell Tracey McCutcheon (born 1961) is a Canadian religion scholar with a PhD in religious studies from the University of Toronto in 1995. He is a professor
and was department chair from 2001 to 2009 at the University of Alabama. He was one of the editors of the quarterly periodical "Method & Theory in the Study of
Religion", 1997–2001. In 2005, McCutcheon was elected President of the Council of Societies for the Study of Religion, headquartered at Rice University. He is
the founder and series editor for the anthology series, Critical Categories in the Study of Religion.
</item 18>

<item 19>
The Spirit of Notre Dame
The Spirit of Notre Dame is a 1931 American drama film directed by Russell Mack, written by Walter DeLeon, Robert Keith, Richard Schayer and Dale Van Every, and
starring Lew Ayres, Sally Blane, William Bakewell, Andy Devine, Harry Barris and J. Farrell MacDonald. It was released on October 13, 1931, by Universal
Pictures.
</item 19>

<item 20>
Bowling Green Ballpark
Bowling Green Ballpark was designed by architectural firm DLR Group. The outfield wall in Bowling Green Ballpark is unique in that it is concave in right-center
because of the shape of a pre-existing road behind the field. The large video board in right-center includes a 16-foot by 32-foot video screen. Embedded in the
left field wall is a 6-foot by 68-foot LED display board, behind which is a picnic area. There are two grass lawn seating areas- one in left-center and one at
the right field line. The kids play area boasts an inflatable customized with the Hot Rods' logo, a carousel, and a playground. The Reinhart Club is a bar
located on suite level directly behind home plate. Also on the suite level are 10 suites, the Hall of Fame suite, and a party deck, The Coca-Cola Deck.
</item 20>

<item 21>
Frank Boyden
Frank Boyden attended Amherst College, and graduated with the class of 1902. Soon after graduation Boyden secured a position as headmaster of Deerfield Academy,
at that time a public school, largely financed by the town of Deerfield, with an enrollment of fourteen boys and girls. Boyden's style of leadership was
characterized by strong personal relations with the boys, largely built through competitive sports teams. His mentorship of students became the characteristic
elan of the school. Boyden kept his desk in the hallway of the Main Building so as to keep the pulse of the school. As headmaster, he became known for taking in
students who had been expelled from other schools. Boyden, who had seen his work at the school as a steppingstone to law school, remained the school's
headmaster for sixty-six years. Through the years Deerfield joined the ranks of elite private schools such as Exeter and Andover.
</item 21>

<item 22>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 22>

<item 23>
Don Frye
Born of Irish, Scottish and Pennsylvania Dutch descent, Don Frye began wrestling at Buena High School in Sierra Vista, Arizona then in college for Arizona State
University in 1984, where he was trained by fellow future Ultimate Fighting Championship legend, then assistant wrestling coach, Dan Severn. In 1987, he won the
freestyle and Greco-Roman events during an Olympic qualifier. A year later, he transferred to Oklahoma State University–Stillwater, where he encountered another
future UFC star amongst his teammates: Randy Couture.
</item 23>

<item 24>
Missouri Western State University
Missouri Western State University was founded in 1915 as a two-year institution called St. Joseph Junior College and held courses in the original location of
Central High School at 13th and Patee. In 1933 when Central High School moved to its current location the junior college relocated to the Robidoux Polytechnic
High School building at 10th Street between Edmond and Charles. In 1917 it adopted the Griffon as its mascot.
</item 24>

<item 25>
Washington University in St. Louis
Washington University's North Campus and West Campus principally house administrative functions that are not student focused. North Campus lies in St. Louis
City near the Delmar Loop. The University acquired the building and adjacent property in 2004, formerly home to the Angelica Uniform Factory. Several University
administrative departments are located at the North Campus location, including offices for Quadrangle Housing, Accounting and Treasury Services, Parking and
Transportation Services, Army ROTC, and Network Technology Services. The North Campus location also provides off-site storage space for the Performing Arts
Department. Renovations are still ongoing; recent additions to the North Campus space include a small eatery operated by Bon Appétit Management Company, the
University's on-campus food provider, completed during spring semester 2007, as well as the Family Learning Center, operated by Bright Horizons and opened in
September 2010.
</item 25>

<item 26>
Clemson–South Carolina rivalry
College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia
Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
</item 26>

<item 27>
Cardinal (Catholic Church)
It is because of the scarlet color of cardinals' vesture that the bird of the same name has become known as such.[citation needed]
</item 27>

<item 28>
The Green (Dartmouth College)
The Green (formally the College Green) is a grass-covered field and common space at the center of Dartmouth College, an Ivy League university located in
Hanover, New Hampshire, United States. It was among the first parcels of land obtained by the College upon its founding in 1769, and is the only creation of the
18th century remaining at the center of the campus. After being cleared of pine trees, it initially served as a pasture and later as an athletic field for
College sporting events. Today, it is a central location for rallies, celebrations, and demonstrations, and serves as a general, all-purpose recreation area.
The College describes the Green as "historic" and as the "emotional center" of the institution.
</item 28>

<item 29>
Randi Mayem Singer
Randi Mayem Singer earned her undergraduate degree in political science at the University of California, Berkeley, before pursuing a career in broadcast
journalism. Before selling her first script, Singer worked as a news reporter for KMEL San Francisco and as a news anchor for LA radio stations KRLA, KRTH and
KFI, using the pseudonym Randi Allison.
</item 29>

<item 30>
Dundas Shamrocks Junior Rugby League Football Club
The Dundas Shamrocks Junior Rugby League Football Club was formed in the mid-1960s as an attachment to St Patrick's Marist College Dundas' sports auxiliary for
weekend rugby league within the Balmain Junior Rugby League competition. In the mid-1990s the school sports auxiliary ceased to exist and the club was
rechristened the Dundas Shamrocks. The club has been a member of the Balmain Junior Rugby League since its inception in the 1960s and provides teams for age
groups from under 6's to A-Grade.
</item 30>

<item 31>
List of My Name Is Earl characters
Carlton Hickey (played by Beau Bridges) is Earl and Randy's father. He first appears in ``Cost Dad the Election ''where he had run for mayor but lost because of
Earl's shenanigans that got the latter arrested. He originally ran for mayor because of the airport flight path was directed over his residential area, causing
his entire house to vibrate several times a day, which angers him very much. He is sorely disappointed in his sons and refused to have anything to do with Earl.
However, he gradually realizes his son's efforts to improve his life were sincere and he and Earl are able to mend their relationship. In the episode`` Dad's
Car'', he says that he had originally planned to name Earl after himself, but had put in an extra loop on the ``C ''when using cursive writing on the birth
certificate.
</item 31>

<item 32>
Beaver Dam High School (Wisconsin)
Beaver Dam High School is a public high school located in Beaver Dam, Wisconsin. It is a part of the Beaver Dam Unified School District. it had an enrollment of
1,045 students. Its mascot is the Golden Beaver.
</item 32>

<item 33>
Sousa Archives and Center for American Music
The Sousa Archives and Center for American Music (SACAM) documents American music through historical artifacts and archival records in multiple formats. The
center is part of the University of Illinois at Urbana–Champaign's library system and the University of Illinois School of Music.
</item 33>

<item 34>
Kimbrough Memorial Stadium
Kimbrough Memorial Stadium is a stadium in Canyon, Texas. It is owned by Canyon Independent School District, and is primarily primarily used for American
football. It is the home stadium for Canyon High School and Randall High School of Canyon Independent School District, and is the former home of West Texas A&M
University. The stadium holds 20,000 people and was built in 1959. It was originally called Buffalo Bowl on Canyon Hill but was renamed Kimbrough Memorial
Stadium in 1971 in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
</item 34>

<item 35>
Randy and Sharon Marsh
Randy Marsh and Sharon Marsh (née Kimble) are fictional characters in the animated television series "South Park". They are the most prominent set of parents on
the show and a middle-class married couple who raise their 10-year-old son Stan and 13-year-old daughter Shelly in the fictional town of South Park, Colorado.
Their first names are derived from the first names of series co-creator Trey Parker's parents, and Parker describes Randy as "the biggest dingbat in the entire
show". According to the season 16 episode "Reverse Cowgirl", the Marsh home address is 260 Avenidas de los Mexicanos.
</item 35>

<item 36>
Richard Tardits
Richard Tardits (born July 30, 1965), is a former American football linebacker for the New England Patriots of the National Football League, and a former rugby
player for the United States national rugby union team. He held the record for most sacks in a career at the University of Georgia, until surpassed by David
Pollack in 2004, and he was referred to as 'Le Sack' by fans because of his French birth.
</item 36>

<item 37>
Ron Ehrenreich
Ron Ehrenreich (born 1950) is an American credit union officer and teacher. He was the Vice-Presidential candidate for the Socialist Party USA in the 1988
United States presidential election, as the running mate of Willa Kenoyer. The ticket received 3,882 votes, 2,587 of the votes came from New Jersey. He has been
the treasurer of the Syracuse Cooperative Federal Credit Union since its opening in 1982. He later ran as a Green Party candidate for Onondaga County, New York
Comptroller in 1999. Ron is married to Sondra Roth, and has two children, Hanah and Sam.
</item 37>

<item 38>
Alexis Caswell Angell
Angell was the son of James Burrill Angell and Sarah Swope Caswell, and was named for his maternal grandfather, Alexis Caswell, later President of Brown
University. Angell was 14 when his family moved to Ann Arbor, Michigan when his father was appointed President of the University of Michigan. In 1880, he
married Fanny Cary Cooley, daughter of Law Professor Thomas McIntyre Cooley.
</item 38>

<item 39>
Conrad Ricamora
Conrad Wayne Ricamora (born February 17, 1979) is an American actor and singer, best known for his portrayal of Oliver Hampton on ABC's legal drama series How
to Get Away with Murder.
</item 39>

<item 40>
University of Miami
University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years
ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost
Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S.
Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis
Website www.miami.edu
</item 40>

<item 41>
Vance C. McCormick
Vance Criswell McCormick (June 19, 1872 – June 16, 1946) was an American politician and prominent businessman from Harrisburg, Pennsylvania. He served as mayor
of Harrisburg from 1902 to 1905 and as United States Democratic National Committee chairman from 1916 to 1919. He was appointed chair of the American delegation
at the Treaty of Versailles in 1919, under President Woodrow Wilson.
</item 41>

<item 42>
University of Notre Dame
The library system also includes branch libraries for Architecture, Chemistry & Physics, Engineering, Law, and Mathematics as well as information centers in the
Mendoza College of Business, the Kellogg Institute for International Studies, the Joan B. Kroc Institute for International Peace Studies, and a slide library in
O'Shaughnessy Hall. A theology library was also opened in fall of 2015. Located on the first floor of Stanford Hall, it is the first branch of the library
system to be housed in a dorm room. The library system holds over three million volumes, was the single largest university library in the world upon its
completion, and remains one of the 100 largest libraries in the country.
</item 42>

<item 43>
Ted Wright Stadium
Ted Wright Stadium is a 13,500-seat multi-purpose stadium in Savannah, Georgia. The facility is located on the campus of Savannah State University and is named
in honor of Theodore Wright who served as the Tiger's head football coach from 1947-1949.
</item 43>

<item 44>
Ernest P. Worrell
Ernest P. Worrell is a fictional character portrayed by American actor Jim Varney in a series of television commercials, primarily shot on digital video (a
novelty at the time), and later in a television series (Hey Vern, It's Ernest!) as well as a series of feature films. Ernest was created by the Nashville
advertising agency Carden & Cherry and was used in various local television ad campaigns. The only national products he promoted were The Coca - Cola Company's
sodas, Chex, and Taco John's. The first Ernest commercial, filmed in 1980, advertised an appearance by the Dallas Cowboys Cheerleaders at Beech Bend Park, an
amusement park near Bowling Green, Kentucky. The format of the commercials seldom varied.
</item 44>

<item 45>
List of Chicago Med characters
Cornelius Rhodes (D.W. Moffett) is the father of Dr. Connor Rhodes. He runs the family business Dolen Rhodes, a high - end department store started by his
father. His wife Elizabeth died at some point before the pilot. As the only son and heir to the family fortune, Connor was expected to follow his father into
the family business but eschews it for medicine. Elizabeth's death and Connor's choice to go into medicine lead to a bitter estrangement between father and son.
</item 45>

<item 46>
McCormick Row House District
The McCormick Row House District is a group of houses located in the Lincoln Park community area in Chicago, Illinois, USA. It sits between East and West parts
of DePaul University's Lincoln Park Campus and is independent from the school. They were built between 1884 and 1889 and used by the McCormick Theological
Seminary to gain rental income. They were designed in the Queen Anne Style by the A. M. F. Colton and Son architects and joined the list of Chicago Landmarks
May 4, 1971. The McCormick Row House District also lies within the boundaries of the Sheffield Historic District.
</item 46>

<item 47>
Cody Martin
Cody Martin (played by Cole Sprouse) is a main character created by Danny Kallis and Jim Geoghan for "The Suite Life of Zack & Cody" and its sequel/spin-off
"The Suite Life on Deck". Cody also appeared on cross-over episodes of other Disney Channel series, such as "That's So Raven", "Wizards of Waverly Place",
"Hannah Montana", "I'm in the Band", "So Random!" and the special, "".
</item 47>

<item 48>
WKRP in Cincinnati
The opening theme, a soft rock / pop number called ``WKRP In Cincinnati Main Theme, ''was composed by Tom Wells, with lyrics by series creator Hugh Wilson, and
was performed by Steve Carlisle. An urban legend circulated at the time that Richard Sanders (who had comparable vocal characteristics to Carlisle) had recorded
the song. Wilson stated in the commentary for the first season's DVD set that this was simply not true. (Sanders would later`` sing'' the lyrics in a promo spot
on VH1 for The New WKRP in Cincinnati, which parodied the U2 song, ``Numb. '')
</item 48>

<item 49>
Penn State Nittany Lions football
Established in 1887, the Nittany Lions have achieved numerous on - field successes, the most notable of which include two consensus national championships (1982
and 1986), four Big Ten Conference Championships (in 1994, 2005, 2008, and 2016), and 48 appearances in college bowl games, with a postseason bowl record of 29
-- 17 -- 2. The team is also # 8 all - time in total - wins, one game behind Oklahoma and Alabama. The Nittany Lions play their home games at Beaver Stadium,
located on - campus in University Park, Pennsylvania. With an official seating capacity of 106,572, Beaver Stadium is the second - largest stadium in the
western hemisphere, behind only Michigan Stadium in Ann Arbor, Michigan. The team is currently coached by James Franklin.
</item 49>

<item 50>
Benny Beaver
Benny Beaver is the official mascot of Oregon State University and winner of the 2011 Capital One Mascot of the Year write - in campaign. The exact date of when
the name was first used as the university's mascot is not known, but photographs in the school's yearbook document its use as early as the 1940s.
</item 50>

<item 51>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 51>

<item 52>
Alan Roach
Alan Roach is an American sports announcer and radio personality. He currently is the public address announcer for the Minnesota Vikings, Colorado Avalanche,
and Colorado Rapids. Roach is also the voice of NFL events worldwide, and a public address announcer at 5 Olympic Games. He was the voice of the underground
train system in Denver International Airport. His announcing credits include 8 Super Bowls, 5 Olympic gold medal hockey games, and multiple All-Star games for
the National Football League, National Hockey League, and Major League Baseball.
</item 52>

<item 53>
Leo Harris
Leo A. Harris (August 6, 1904 – April 22, 1990) was an American athlete, coach, and athletic director. He played college football at Stanford University,
coached football and basketball at Fresno State College, and was the first athletic director for the University of Oregon, bringing success to a financially
troubled system. He was also known for his handshake deal with Walt Disney that permitted the University of Oregon to use the likeness of Donald Duck as the
basis for its mascot, the Oregon Duck.
</item 53>

<item 54>
Arkansas Razorbacks football
The Arkansas Razorbacks football program represents the University of Arkansas, located in Fayetteville, Arkansas, in the sport of American football. The
Razorbacks compete in the Football Bowl Subdivision (FBS) of the National Collegiate Athletic Association (NCAA) and the Western Division of the Southeastern
Conference (SEC). The program has 1 claimed national championship awarded by the Football Writers Association of America (FWAA) and Helms Athletic Foundation
(HAF) in 1964, 1 unclaimed national championship awarded by the Foundation for the Analysis of Competitions and Tournaments (FACT) in 1977, 13 conference
championships, 45 All - Americans, and an all - time record of 701 -- 475 -- 40. The Razorbacks are the 23rd - ranked team in college football history by total
number of wins. Home games are played at locations on or near the two largest campuses of the University of Arkansas System: Donald W. Reynolds Razorback
Stadium in Fayetteville, and War Memorial Stadium in Little Rock.
</item 54>

<item 55>
Dog with a Blog
The Voice of ``Stan ''(Stephen Full) is the James - Jennings family's new dog who blogs and talks. He keeps his secret of talking from Ellen and Bennett, and
the only people who know that Stan can talk are Avery, Tyler, Chloe, Karl, and Grandma James. Stan hates noisy pomeranians and has a deep love of poodles. It is
shown that Avery is his favorite child which is also based on the fact they talk to each other the most of the three kids. As shown in`` World of Woofcraft'',
he likes the game ``Realm of the Tower ''. Although at times he seems almost human, he is still a dog and has many dog qualities and is very sensitive about it.
Stan, while he does not like to admit it, is also part cat and blames the fact that his dog ancestor`` married'' his one cat ancestor because it was the 1970s.
Stan has a beloved toy monkey named Robert who is his companion. Grandma James found Robert while cleaning the family room and announced that the toy was so
disgustingly filthy, it was going straight to the trash.
</item 55>

<item 56>
Biff, the Michigan Wolverine
BLUE, the Wolverine was a live wolverine who served as a team mascot at University of Michigan Wolverines football games and was later kept in a small zoo at
the University of Michigan in the 1920s and 1930s. In the mid-1920s, before the acquisition of a live wolverine, the University of Michigan used a mounted and
stuffed wolverine, also named ``Biff '', as the team mascot.
</item 56>

<item 57>
Yale University
Between 1892, when Harvard and Yale met in one of the first intercollegiate debates, and 1909, the year of the first Triangular Debate of Harvard, Yale, and
Princeton, the rhetoric, symbolism, and metaphors used in athletics were used to frame these early debates. Debates were covered on front pages of college
newspapers and emphasized in yearbooks, and team members even received the equivalent of athletic letters for their jackets. There even were rallies sending off
the debating teams to matches. Yet, the debates never attained the broad appeal that athletics enjoyed. One reason may be that debates do not have a clear
winner, as is the case in sports, and that scoring is subjective. In addition, with late 19th-century concerns about the impact of modern life on the human
body, athletics offered hope that neither the individual nor the society was coming apart.
</item 57>

<item 58>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 58>

<item 59>
Main Hall (Lawrence University)
Main Hall is an academic building on the campus of Lawrence University in Appleton, Wisconsin. Constructed in 1853, it was listed on the National Register of
Historic Places in 1974.
</item 59>

<item 60>
George Wolfman
George Wolfman was an American college baseball coach who led the California Golden Bears baseball team from 1955 through 1973, including the Bear's second
national championship in the 1957 College World Series.
</item 60>

<item 61>
PK Park
PK Park is named after former Oregon athletic director Pat Kilkenny, whose donations helped to fund the stadium. Designed by sport architect DLR Group, PK Park
has 3,000 fixed seats in the main seating bowl and a total capacity of 4,000 spectators. Fan amenities include a video board, landscaped areas for hospitality,
a tiered party plaza called "Fowl Territory", a picnic plaza, and eight upper level suites. It is located just east of Autzen Stadium; the baseball park was
built on the northeast section of the football stadium's parking lot.
</item 61>

<item 62>
Rudy Boesch
Boesch was born and raised in Rochester, New York, and enlisted in the United States Navy at age 17. He became a Underwater Demolition Team (UDT) Frogman in
1951, serving on two UDT Teams. He was chosen as one of the first SEALs, becoming Chief of the Boat of newly created SEAL Team TWO in 1962. Starting in 1968 and
1970, Boesch completed two combat deployments during the Vietnam War, where he earned the Bronze Star for heroic action. During that time and later, Boesch set
physical and operational standards at SEAL Team TWO. In 1987, he became Senior Enlisted Advisor for United States Special Operations Command. Designated the
"Bullfrog", the longest-serving SEAL still on active duty, Boesch achieved considerable renown within the force for his physical fitness training regimens and
his military appearance. After 45 years of continuous service, he retired from the Navy in 1990 as a Master Chief Petty Officer.
</item 62>

<item 63>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 63>

<item 64>
Randy Conrads
Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc.
Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001
Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
</item 64>

<item 65>
Maynard Evans High School
Maynard Evans High School is a high school located in Orlando, Florida, United States, served by Orange County Public Schools. The school's name is often
shortened to "Evans High School" or "E-HIGH", and the mascot for the school are the Trojans.
</item 65>

<item 66>
Texas A&M University
Texas A&M University (Texas A&M, TAMU / ˈtæmuː /, or A&M) is a coeducational public research university in College Station, Texas, United States. It is a state
university and is a member of the Texas A&M University System. The Texas A&M system endowment is one of the 10 biggest in the nation. Texas A&M's student body
is the largest in Texas and one of the largest in the United States. Texas A&M's designation as a land, sea, and space grant institution -- the only university
in Texas to hold all three designations -- reflects a range of research with ongoing projects funded by organizations such as the National Aeronautics and Space
Administration (NASA), the National Institutes of Health, the National Science Foundation, and the Office of Naval Research. In 2001, Texas A&M was inducted as
a member of the Association of American Universities. The school's students, alumni -- over 450,000 strong -- and sports teams are known as Aggies. The Texas
A&M Aggies athletes compete in 18 varsity sports as a member of the Southeastern Conference.
</item 66>

<item 67>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
</item 67>

<item 68>
Stan Allen
Stan Allen is an American architect, theorist and former dean of Princeton University School of Architecture. He received a B.A. from Brown University, a
B.Arch. from Cooper Union and an M.Arch. from Princeton University. He has worked in the offices of Richard Meier and Rafael Moneo, and was formerly the
director, with landscape architect James Corner, of Field Operations. His practice, Stan Allen Architect, is based in New York City.
</item 68>

<item 69>
Big Mouth (TV series)
Nick Kroll as: Nick Birch, an adolescent boy, with a mother named Diane who babies him and father named Elliot who overshares. He also has an older brother
named Judd and a sister named Leah. Maurice the Hormone Monster, a wild thing - type monster who follows Andrew around and is responsible for his brooding
sexual desires, which frequently occur at inappropriate moments. Coach Steve, the middle school gym class teacher, who is incompetent and overly talkative,
often trying to get his colleagues -- or even the students -- to hang out (often to no avail). It is heavily implied that the coach may be mentally disabled.
Kroll also voices Lola, Lady Liberty, a ladybug, Joe Walsh, the ghosts of Picasso and Richard Burton, and Sylvester Stallone.
</item 69>

<item 70>
North Carolina
In Raleigh many tourists visit the Capital, African American Cultural Complex, Contemporary Art Museum of Raleigh, Gregg Museum of Art & Design at NCSU, Haywood
Hall House & Gardens, Marbles Kids Museum, North Carolina Museum of Art, North Carolina Museum of History, North Carolina Museum of Natural Sciences, North
Carolina Sports Hall of Fame, Raleigh City Museum, J. C. Raulston Arboretum, Joel Lane House, Mordecai House, Montfort Hall, and the Pope House Museum. The
Carolina Hurricanes NHL hockey team is also located in the city.
</item 70>

<item 71>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 71>

<item 72>
Pennsylvania State University
The Pennsylvania State University (commonly referred to as Penn State or PSU) is a state - related, land - grant, doctoral university with campuses and
facilities throughout Pennsylvania. Founded in 1855, the university has a stated threefold mission of teaching, research, and public service. Its instructional
mission includes undergraduate, graduate, professional and continuing education offered through resident instruction and online delivery. Its University Park
campus, the flagship campus, lies within the Borough of State College and College Township. It has two law schools: Penn State Law, on the school's University
Park campus, and Dickinson Law, located in Carlisle, 90 miles south of State College. The College of Medicine is located in Hershey. Penn State has another 19
commonwealth campuses and 5 special mission campuses located across the state. Penn State has been labeled one of the ``Public Ivies, ''a publicly funded
university considered as providing a quality of education comparable to those of the Ivy League.
</item 72>

<item 73>
Riverside Plaza
Riverside Plaza is a modernist and brutalist apartment complex designed by Ralph Rapson that opened in Minneapolis, Minnesota in 1973. Situated on the edge of
downtown Minneapolis in the Cedar-Riverside neighborhood, and next to both the University of Minnesota's West Bank and Augsburg University, the site contains
the 39-story McKnight Building, the tallest structure outside of the city's central business district. Initially known as Cedar Square West, exterior shots of
the complex were featured on television as the residence of Mary Richards in sixth and seventh seasons of "The Mary Tyler Moore Show".
</item 73>

<item 74>
Sheridan Snyder Tennis Center
The Sheridan Snyder Tennis Center at the University of Virginia opened in 1997 right next to Memorial Gymnasium. The 13-court facility showcases Virginia's
men's and women's tennis teams.
</item 74>

<item 75>
Pittsburgh Condors
The Pittsburgh Condors were a professional basketball team in the original American Basketball Association. Originally called the Pittsburgh Pipers, they were a
charter franchise of the ABA and captured the first league title. The team played their home games in Pittsburgh's Civic Arena.
</item 75>

<item 76>
Marty Murray
Marty Murray (born February 16, 1975) is a Canadian former professional ice hockey centre who played eight seasons in the National Hockey League (NHL) for the
Calgary Flames, Philadelphia Flyers, Carolina Hurricanes and Los Angeles Kings. He is currently the head coach of the Minot Minotauros.
</item 76>

<item 77>
Tucson, Arizona
On Sentinel Peak (also known as "'A' Mountain"), just west of downtown, there is a giant "A" in honor of the University of Arizona. Starting in about 1916, a
yearly tradition developed for freshmen to whitewash the "A", which was visible for miles. However, at the beginning of the Iraq War, anti-war activists painted
it black. This was followed by a paint scuffle where the "A" was painted various colors until the city council intervened. It is now red, white and blue except
when it is white or another color decided by a biennial election. Because of the three-color paint scheme often used, the shape of the A can be vague and
indistinguishable from the rest of the peak. The top of Sentinel Peak, which is accessible by road, offers an outstanding scenic view of the city looking
eastward. A parking lot located near the summit of Sentinel Peak was formerly a popular place to watch sunsets or view the city lights at night.
</item 77>

<item 78>
Valley City State University
Valley City State University (VCSU) is an institution of higher learning in Valley City, North Dakota, United States, part of the eleven-member North Dakota
University System.
</item 78>

<item 79>
Peter Conrad (sociologist)
Peter Conrad (born 1945, raised in New Rochelle, NY) is an American medical sociologist who has researched and published on numerous topics including ADHD, the
medicalization of deviance, the experience of illness, wellness in the workplace, genetics in the news, and biomedical enhancements.
</item 79>

<item 80>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 80>

<item 81>
Art Annex
The Art Annex is a historic building on the campus of the University of New Mexico in Albuquerque, New Mexico. Built in 1926, it originally served as the
university's library. The building was designed by Trost & Trost and Elson H. Norris and features a Mayan-influenced hybrid form of Pueblo Revival architecture.
It was listed in the New Mexico State Register of Cultural Properties in 1975 and the National Register of Historic Places in 1988.
</item 81>

<item 82>
Leslie Kirwan
Leslie A. Kirwan is an American government official and college administrator who currently serves as the Faculty of Arts and Sciences Dean for Administration
and Finance at Harvard University.
</item 82>

<item 83>
J. P. Hayes
Hayes was born and raised in Appleton, Wisconsin. He attended the University of Texas at El Paso, where he was a member of the golf team. He majored in
marketing and graduated in 1988. In 1989, he turned professional.
</item 83>

<item 84>
Pretty in Pink
Molly Ringwald as Andie Walsh Harry Dean Stanton as Jack Walsh Jon Cryer as Philip F. ``Duckie ''Dale Annie Potts as Iona James Spader as Steff McKee Andrew
McCarthy as Blane McDonough Kate Vernon as Benny Hanson Andrew Dice Clay as Bouncer Kristy Swanson as Duckette Alexa Kenin as Jena Hoeman Dweezil Zappa as Simon
Gina Gershon as Trombley
</item 84>

<item 85>
Alma Mater (Illinois sculpture)
The Alma Mater is a bronze statue by sculptor Lorado Taft, a beloved symbol of the University of Illinois at Urbana-Champaign. The 10,000-pound statue depicts a
mother-figure wearing academic robes and flanked by two attendant figures representing "Learning" and "Labor", after the University's motto "Learning and
Labor." Sited at the corner of Green and Wright Streets at the heart of the campus, the statue is an iconic figure for the university and a popular backdrop for
student graduation photos. It is appreciated for its romantic, heraldic overtones and warmth of pose. The statue was removed from its site at the entrance to
the university for restoration in 2012 and was returned to its site in the spring of 2014.
</item 85>

<item 86>
Christopher Masterson
Christopher Kennedy Masterson (born January 22, 1980) is an American actor and disc jockey known best for his role as Francis on Malcolm in the Middle. He is
the younger brother of That '70s Show cast member Danny Masterson, older brother of The Walking Dead cast member Alanna Masterson, and older brother of Last Man
Standing cast member Jordan Masterson.
</item 86>

<item 87>
Glenn Chadbourne
Glenn Chadbourne attended Lincoln Academy before continuing his education at The Portland School of Art. He also attended the University of Maine at Augusta, as
well as the University of Southern Maine.
</item 87>

<item 88>
Nathan Scott
Occupation Sports agent (for Fortitude) Former: Basketball coach (Tree Hill Ravens) Basketball player in the NBA (Point guard for the Charlotte Bobcats)
</item 88>

<item 89>
Wes Schulmerich
Edward Wesley Schulmerich (August 21, 1901 – June 26, 1985) was an American Major League Baseball player from the state of Oregon. A native of the state, he
played baseball and football at what is now Oregon State University where he participated in three sports. On the football team, he played three positions and
earned the nickname of Ironhorse and all-conference honors. In baseball, he was a right-handed outfielder and after leaving school started his professional
career in the minor leagues. Schulmerich then became the first player from the school to make it to the Major Leagues, playing for three teams in the early
1930s. He is a member of the Oregon State University Sports Hall of Fame and the Oregon Sports Hall of Fame.
</item 89>

<item 90>
University of Notre Dame
The television station, NDtv, grew from one show in 2002 to a full 24-hour channel with original programming by September 2006. WSND-FM serves the student body
and larger South Bend community at 88.9 FM, offering students a chance to become involved in bringing classical music, fine arts and educational programming,
and alternative rock to the airwaves. Another radio station, WVFI, began as a partner of WSND-FM. More recently, however, WVFI has been airing independently and
is streamed on the Internet.
</item 90>

<item 91>
Robert Khayat
Robert Conrad "Bob" Khayat (born April 18, 1938) was the 15th Chancellor of the University of Mississippi. He was appointed in 1995. Khayat, a former student of
the University of Mississippi, is the only Chancellor of the university to be a member of the Student Hall of Fame there. He has B.A. and J.D. degrees from the
University of Mississippi and a LL.M. degree from Yale University.
</item 91>

<item 92>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 92>

<item 93>
Milwaukee Badgers
The Milwaukee Badgers were a professional American football team, based in Milwaukee, Wisconsin, that played in the National Football League from 1922 to 1926.
The team played its home games at Athletic Park, later known as Borchert Field, on Milwaukee's north side. The team was notable for having a large number of
African-American players for the time.
</item 93>

<item 94>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 94>

<item 95>
Maria Goranova
Maria Goranova (Bulgarian: Мария Горанова) is an associate professor of management at the University of Wisconsin Milwaukee. She conducts research on
shareholder empowerment and activism, corporate governance, and corporate strategy. She serves on the editorial board of Journal of Management, and is a member
of the Academy of Management, International Association for Business and Society, and Strategic Management Society. Her research has been published in a number
of leading journals including Strategic Management Journal, Organization Science, Academy of Management Perspectives, Journal of Business Research, and Academy
of Management Proceedings. She is also recipient of Distinguished Paper and Best Reviewer Awards from the Academy of Management.
</item 95>

<item 96>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 96>

<item 97>
University of Notre Dame
It also operates facilities in Chicago and Cincinnati for its executive MBA program. Additionally, the Alliance for Catholic Education program offers a Master
of Education program where students study at the university during the summer and teach in Catholic elementary schools, middle schools, and high schools across
the Southern United States for two school years.
</item 97>

<item 98>
Eugene P. Ruehlmann
Born in Cincinnati, Ohio, Ruehlmann served in the United States Marine Corps during World War II. Ruehlmann then received his bachelor's degree from the
University of Cincinnati and his law degree from Harvard Law School. He then practiced law. In 1959, Ruehlmann was elected to the Cincinnati City Council and
then served as Mayor of Cincinnati from 1967 to 1971. During his tenure as mayor he oversaw the building of Riverfront Stadium and helped bring the Cincinnati
Bengals to the city. He also made significant efforts to reach out to African American communities in the wake of race riots in 1967. He was a member of the
Republican Party. He died in Cincinnati, Ohio.
</item 98>

<item 99>
Roger Kanet
Roger E. Kanet is an American professor, author and researcher. Before 1994, his work focused mainly on the Cold War, but now he looks at issues of nationalism
and Russian foreign policy. He has been the Associate Vice Chancellor and Chair of the Political Science Department at the University of Illinois at
Urbana-Champaign, and Dean of the School of International Studies at the University of Miami.
</item 99>

<item 100>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 100>
=== END ITEM id=6dfe94fa503cf56f ===

=== ITEM id=715efe5d00f5b3c5 ===
Gold sentences and facts:
Sentence 0: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 0.0: The Tucson metro area is served by many local television stations.
  Fact 0.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 0.2: The Tucson DMA has 433,310 homes.
  Fact 0.3: The Tucson DMA has 0.39% of the total U.S. homes.
  Fact 0.4: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 0.5: KVOA 4 is an NBC station serving Tucson.
  Fact 0.6: KGUN 9 is an ABC station serving Tucson.
  Fact 0.7: KMSB-TV 11 is a Fox station serving Tucson.
  Fact 0.8: KOLD-TV 13 is a CBS station serving Tucson.
  Fact 0.9: KTTU 18 is a My Network TV station serving Tucson.
  Fact 0.10: KWBA 58 is a The CW station serving Tucson.
  Fact 0.11: KUAT-TV 6 is a PBS affiliate.
  Fact 0.12: KUAT-TV 6 is run by the University of Arizona.
  Fact 0.13: Sister station KUAS 27 is run by the University of Arizona.
Sentence 1: Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
  Fact 1.0: Summit is a census-designated place (CDP) in Pima County, Arizona, United States.
  Fact 1.1: The population of Summit was 3,702 at the 2000 census.
Sentence 2: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 2.0: Pima County Natural Resources, Parks and Recreation is an agency within Pima County, Arizona.
  Fact 2.1: Pima County Natural Resources, Parks and Recreation manages the natural resources of Pima County.
  Fact 2.2: Pima County Natural Resources, Parks and Recreation manages the parks of Pima County.
  Fact 2.3: Pima County Natural Resources, Parks and Recreation manages the recreation offerings of Pima County.
  Fact 2.4: Pima County Natural Resources, Parks and Recreation's responsibilities include Tucson, AZ.

Retrieved items:
<item 1>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 1>

<item 2>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 2>

<item 3>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 3>

<item 4>
KPBD
KPBD (89.3 FM) is a defunct American non-commercial educational radio station that was licensed to serve the community of Big Spring, the county seat of Howard
County, Texas. The station's broadcast license was held by Paulino Bernal Evangelism. The station began broadcasting in June 2005 and went dark in May 2009
which led to the cancellation of the station's broadcast license in June 2011.
</item 4>

<item 5>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 5>

<item 6>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 6>

<item 7>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 7>

<item 8>
Phoenix (German TV station)
Phoenix (stylised as phoenıx) is a German free-to-air television channel which is operated jointly by public-service broadcasters ARD and ZDF. It broadcasts
documentaries, news, special events coverage and discussion programmes. Phoenix's headquarters are in Bonn, the former West German capital.
</item 8>

<item 9>
Summit, Arizona
Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
</item 9>

<item 10>
Pima County Natural Resources, Parks and Recreation
Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation
offerings within Pima County including Tucson, AZ.
</item 10>
=== END ITEM id=715efe5d00f5b3c5 ===
