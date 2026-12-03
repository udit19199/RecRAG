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

=== ITEM id=4e3714b7bceafe12 ===
Gold sentences and facts:
Sentence 0: University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S. Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis Website www.miami.edu
  Fact 0.0: University of Miami's Latin name is Universitas Miamiensis.
  Fact 0.1: University of Miami's motto is Magna est veritas (Latin), meaning "Great is the truth" in English.
  Fact 0.2: University of Miami is a private institution.
  Fact 0.3: University of Miami was established in 1925, 93 years ago (as of 2018).
  Fact 0.4: University of Miami's academic affiliations are NAICU, SURA and ORAU.
  Fact 0.5: University of Miami's endowment was $949 million in 2017.
  Fact 0.6: University of Miami's budget was $3.3 billion in 2016.
  Fact 0.7: University of Miami's chairman is Richard D. Fain.
  Fact 0.8: University of Miami's president is Julio Frenk.
  Fact 0.9: University of Miami's provost is Jeffrey Duerk.
  Fact 0.10: University of Miami has 3,045 academic staff.
  Fact 0.11: University of Miami has 10,985 administrative staff.
  Fact 0.12: University of Miami has 16,801 students.
  Fact 0.13: University of Miami has 10,849 undergraduates.
  Fact 0.14: University of Miami has 5,952 postgraduates.
  Fact 0.15: University of Miami is located in Coral Gables, Florida, U.S.
  Fact 0.16: University of Miami has a suburban campus.
  Fact 0.17: University of Miami's total campus is 453 acres (1.83 km).
  Fact 0.18: University of Miami's colors are orange, green and white.
  Fact 0.19: University of Miami's nickname is Hurricanes.
  Fact 0.20: University of Miami is in the NCAA Division I and the ACC.
  Fact 0.21: University of Miami's mascot is Sebastian the Ibis.
  Fact 0.22: University of Miami's website is www.miami.edu.
Sentence 1: A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 - 1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 - 1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director for eight years.
  Fact 1.0: Clay is a graduate of the Northwestern University school of speech under Alvina Krause.
  Fact 1.1: Clay taught at Oberlin College from 1956 to 1957.
  Fact 1.2: Clay taught at the University of Miami from 1957 to 1961.
  Fact 1.3: Clay taught at the University of South Florida from 1961 to 1966.
  Fact 1.4: Clay headed the Professional Actors Training Programs at Southern Methodist University from 1966 to 1986.
  Fact 1.5: Clay headed the Professional Actors Training Programs at the University of Washington from 1986 to 1991.
  Fact 1.6: While in Dallas, Clay founded "Stage #1," a professional acting company.
  Fact 1.7: Clay served as artistic director of Stage #1 for eight years.

Retrieved items:
<item 1>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 1>

<item 2>
James T. Schleifer
James Thomas Schleifer is an American historian, and emeritus Dean of the Mother Irene Gill Memorial Library, and professor at the College of New Rochelle.
</item 2>

<item 3>
Jamsetji Tata
Jamsetji Tata joined his father in Mumbai at the age of 14 and enrolled at the Elphinstone College completing his education as a 'Green Scholar' (an equivalent
of a graduate). He was married to Hirabai Daboo while he was still a student. He graduated from college in 1858 and joined his father's trading firm. It was a
turbulent time to start a business as the Indian Rebellion of 1857 had just been suppressed by the British government.
</item 3>

<item 4>
Jill Bauman
Jill Bauman got her Bachelor of Arts from Adelphi University. She did her Graduate work at Adelphi University and Queens College. She is a Life Member of the
Art Students League of New York.
</item 4>

<item 5>
Randy Conrads
Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc.
Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001
Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
</item 5>

<item 6>
John W. Henry
John William Henry II (born September 13, 1949) is an American businessman and investor and the founder of John W. Henry & Company, an investment management
firm. He is the principal owner of The Boston Globe, the Boston Red Sox and Liverpool Football Club and co-owner of Roush Fenway Racing. In March 2006, Boston
Magazine estimated Henry's net worth at $1.1 billion but noted that his company had recently experienced difficulties. In November 2012, the company announced
that it would stop managing clients' money by the end of the year, and Henry confirmed that total assets under the firm's management had fallen from $2.5
billion in 2006 to less than $100 million as of late 2012. As of July 2017, Forbes estimated his net worth to be $2.6 billion.
</item 6>

<item 7>
E Township, Maine
E is an unincorporated township located in Aroostook County, Maine, United States. It is part of the Central Aroostook Unorganized Territory and borders the
towns of Blaine to the east and Westfield to the north. As of the 1990 census, when it was still organized as a plantation, E Plantation had 64 residents.
However, in 1990 its residents decided to disorganize the community and give up control to the state in an effort to reduce taxes. K–12 education for the
community is provided by Maine School Administrative District 42, which also serves neighboring Blaine and Mars Hill. However, because E Plantation withdrew
from the school district following its disorganization, its students are tuitioned.
</item 7>

<item 8>
Tilman Fertitta
Tilman Joseph Fertitta (born June 25, 1957) is an American businessman and television personality. He is the chairman, CEO, and sole owner of Landry's, Inc.,
one of the largest restaurant corporations in the United States. In 2013, his net worth was estimated at $2.4 billion, placing him at No. 235 on the Forbes 400
list of the wealthiest Americans; Forbes calls him the ``World's Richest Restaurateur ''.
</item 8>

<item 9>
Jam Session (album)
Jam Session is a live album by American trumpeters Clifford Brown, Clark Terry and Canadian trumpeter Maynard Ferguson featuring tracks recorded in early 1954
and released on the EmArcy label. The album was recorded at the same session that produced Dinah Washington's "Dinah Jams" and is often credited to the Clifford
Brown All Stars.
</item 9>

<item 10>
Jolly, Texas
Jolly is a city in Clay County, Texas, United States. It is part of the Wichita Falls, Texas Metropolitan Statistical Area. The population was 172 at the 2010
census.
</item 10>

<item 11>
Robert Khayat
Robert Conrad "Bob" Khayat (born April 18, 1938) was the 15th Chancellor of the University of Mississippi. He was appointed in 1995. Khayat, a former student of
the University of Mississippi, is the only Chancellor of the university to be a member of the Student Hall of Fame there. He has B.A. and J.D. degrees from the
University of Mississippi and a LL.M. degree from Yale University.
</item 11>

<item 12>
Ashland Community High School
Ashland Community High School was located in Ashland, Maine, USA. It was part of Maine School Administrative District 32, or MSAD 32, which serves Ashland,
Garfield Plantation, Masardis, Oxbow, Portage Lake and Sheridan, Maine. There was a student population of 200 in school grades 7–12, with eighteen faculty
members as well as administrators, a counselor and three support personnel. The school had achieved accredited status with the New England Association of
Schools and Colleges.
</item 12>

<item 13>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 13>

<item 14>
Early College High School (Salem, Oregon)
Early College High School is a high school in Salem, Oregon, United States that allows high school students to pursue college education early, similar to dual
enrollment programs. When the students begin their junior year they enter cohort 2, which means that they are starting half college classes and half high school
classes. By the time the student is in their senior year they are expected to be in cohort 3 (taking all college classes). Early College High School is located
on the campus of Chemeketa Community College.
</item 14>

<item 15>
Frank Boyden
Frank Boyden attended Amherst College, and graduated with the class of 1902. Soon after graduation Boyden secured a position as headmaster of Deerfield Academy,
at that time a public school, largely financed by the town of Deerfield, with an enrollment of fourteen boys and girls. Boyden's style of leadership was
characterized by strong personal relations with the boys, largely built through competitive sports teams. His mentorship of students became the characteristic
elan of the school. Boyden kept his desk in the hallway of the Main Building so as to keep the pulse of the school. As headmaster, he became known for taking in
students who had been expelled from other schools. Boyden, who had seen his work at the school as a steppingstone to law school, remained the school's
headmaster for sixty-six years. Through the years Deerfield joined the ranks of elite private schools such as Exeter and Andover.
</item 15>

<item 16>
Jon Gray
Jonathan Charles Gray (born November 5, 1991) is an American professional baseball pitcher for the Colorado Rockies of Major League Baseball (MLB). The Rockies
chose Gray with the third pick in the 2013 MLB draft, and he made his MLB debut in 2015. Gray previously attended Eastern Oklahoma State College and the
University of Oklahoma, where he played college baseball.
</item 16>

<item 17>
Black Cobain
Black Cobain attended Virginia State University, graduated magna cum laude, and obtained employment at the Boys & Girls Club, uncertain he could make a viable
living and income from his ambitions as an emcee. During this time, he linked with long-time friend and mentor, Le'Greg O. Harrison, and under his direction
began to professionalize his sound and actively exploit his talent through local performances, collaborations, sets, and freestyles. In 2009, Black signed to
The Board Administration as their first official signee and shortly thereafter left full-time employment to fully pursue emceeing as a career.
</item 17>

<item 18>
Ben Shuldiner
Shuldiner (b. April 19, 1977) was raised in New York, though his family moved considerably when he was a child due to his father Joseph Shuldiner's involvement
in the movement to improve public housing (Joseph Shuldiner eventually became an undersecretary of housing in the Clinton Administration). When Ben Shuldiner
attended Harvard University as an undergraduate, he became involved in labor activism and was selected to join the inaugural class of the AFL-CIO’s Union
Summer, where he worked organizing day care workers in urban Chicago. On campus, he co-founded Harvard’s Progressive Student Labor Movement to fight for living
wages for university employees and also served as a sports writer for The Harvard Crimson. In addition to his primary study of History of Science, he took
graduate-level education courses to earn his teaching credentials and graduated Magna Cum Laude in 1999.
</item 18>

<item 19>
Jay Johnston
Jay Johnston (born October 22, 1968) is an American actor and comedian best known for his work as a writer and cast member on the HBO sketch comedy series "Mr.
Show" and for playing the role of Officer Jay McPherson on "The Sarah Silverman Program".
</item 19>

<item 20>
Emmanuel Christian Seminary
Emmanuel Christian Seminary (formerly Emmanuel School of Religion) is the graduate theological seminary of Milligan College. The school is located near Johnson
City, Tennessee, United States in Elizabethton, Tennessee city limits and in the community of Milligan. The seminary was founded in 1965 as an freestanding
institution, though closely related to Milligan College, but became one of the graduate schools of the college in July 2015. It was founded by church leaders
and scholars within the Christian churches and churches of Christ and the Christian Church (Disciples of Christ) who recognized the need for a seminary rooted
in the heritage of the Stone-Campbell wing of the Reformed tradition while still engaging in theological preparation for ministers. The seminary's campus is
located on a hill overlooking the Appalachian Mountains of northeast Tennessee.
</item 20>

<item 21>
Johnson Village, Colorado
Johnson Village is a small unincorporated community and census-designated place located in central Chaffee County, Colorado, in the United States. As of the
2010 census it had a population of 246.
</item 21>

<item 22>
Kevin J. Collins
Kevin J. Collins (born December 3, 1970) is an American political consultant, veteran of the Army Reserve, and owner of the political consulting firm Gallagher
Hollenbeck. Collins lives in Brooklyn, New York with his wife Kerrin and their 2 children.
</item 22>

<item 23>
Joe Caffie
Joseph Clifford "Rabbit" Caffie (February 14, 1931 – August 1, 2011) was an American professional baseball player who played for the Cleveland Indians. He is
recorded as weighing 180 pounds, batting left-handed and throwing right-handed. He played 44 Major league games from September 13, 1956 to September 28, 1957.
He had previously played for the Cleveland Buckeyes in the Negro leagues as well as the Buffalo Bisons of the International League (AAA) .
</item 23>

<item 24>
James W. Clise House
The James W. Clise House is a house located within Marymoor Park in Redmond, Washington, United States, listed on the National Register of Historic Places.
</item 24>

<item 25>
Anna Claypoole Peale
Anna Claypoole Peale was born on March 6, 1791, in Philadelphia, Pennsylvania, to James Peale (1749–1831) and Mary Chambers Claypoole Peale (1753–1829). Anna
was the fourth of six children, and the third daughter. Her siblings were: Jane Ramsay (1785–1834), Maria (1787–1866), James Jr. (1789–1876), Margaretta
Angelica (1795–1882), Sarah Miriam (Sally) (1800–1885) and Eleanor. Anna was the only child to carry the Claypoole name, and used it throughout her career.
</item 25>

<item 26>
Clayton Lake State Park
Visitor activities include picnicking, camping, and fishing at the lake, as well as viewing one of the most extensive dinosaur trackways in North America.
Clayton Lake was created by the New Mexico Department of Game and Fish in 1955 as a fishing lake and winter waterfowl resting area.
</item 26>

<item 27>
Clay Center, Kansas
As of the census of 2000, there were 4,564 people, 1,979 households, and 1,258 families residing in the city. The population density was 1,762.4 people per
square mile (680.4/km²). There were 2,191 housing units at an average density of 846.0 per square mile (326.6/km²). The racial makeup of the city was 97.98%
White, 0.64% African American, 0.33% Native American, 0.20% Asian, 0.07% from other races, and 0.79% from two or more races. Hispanic or Latino of any race were
0.53% of the population.
</item 27>

<item 28>
Perry Belmont
He attended Everest Military Academy in Hamden, Connecticut; and graduated from Harvard College in 1872; attended the law school in the University of Berlin;
and graduated from the Columbia Law School in 1876. He was admitted to the bar that same year.
</item 28>

<item 29>
John Deere World Headquarters
The John Deere World Headquarters is a complex of four buildings located on 1,400 acres (5.7 km²) of land at One John Deere Place, Moline, Illinois, United
States. The complex serves as corporate headquarters for John Deere.
</item 29>

<item 30>
Alexis Caswell Angell
Angell was the son of James Burrill Angell and Sarah Swope Caswell, and was named for his maternal grandfather, Alexis Caswell, later President of Brown
University. Angell was 14 when his family moved to Ann Arbor, Michigan when his father was appointed President of the University of Michigan. In 1880, he
married Fanny Cary Cooley, daughter of Law Professor Thomas McIntyre Cooley.
</item 30>

<item 31>
Glen, West Virginia
Glen is an unincorporated community in Clay County, West Virginia, United States. Glen is southwest of Clay. Glen has a post office with ZIP code 25088.
</item 31>

<item 32>
Joseph Seigenthaler
Joseph Seigenthaler (born 1959) is an American sculptor and video artist who was born in Nashville, Tennessee. He earned a BFA in painting from the Memphis
College of Art in 1981. Shortly after graduating, he freelanced sculpting life-sized wax figures for wax museums, primarily the Music Valley Wax Museum in
Nashville and the Country Music Wax Museum in Tamworth, Australia. He studied ceramic art at the Appalachian Center for Craft in Smithville, Tennessee between
1984 and 1986. In 1990, he received an MFA from Northern Illinois University.
</item 32>

<item 33>
Mount Meigs Campus
The Mount Meigs Campus is a juvenile corrections facility of the Alabama Department of Youth Services located in Mount Meigs, unincorporated Montgomery County;
the campus serves as the agency's administrative headquarters. The campus, which can house 264 boys, is next to Interstate 85 North and about east of Downtown
Montgomery. Since 2015, the separate J. Walter Wood Treatment facility for 24 girls is also located in the Mount Meigs Campus.
</item 33>

<item 34>
Charlotte Douglas International Airport
Charlotte Douglas International Airport (IATA: CLT, ICAO: KCLT, FAA LID: CLT) is a joint civil - military public international airport located in Charlotte,
North Carolina, United States. Established in 1935 as Charlotte Municipal Airport, in 1954 the airport was renamed Douglas Municipal Airport after former
Charlotte mayor Ben Elbert Douglas Sr., who had overseen the airport's construction. The airport gained its current name in 1982 and, as of September 2017, it
is the second largest hub for American Airlines after Dallas / Fort Worth International Airport, with service to 161 domestic and international destinations. As
of 2016 it was the 11th busiest airport in the United States, ranked by passenger traffic and 6th by aircraft movements. It was also the 7th busiest airport in
the world ranked by aircraft movements However, Charlotte is the largest airport in the United States without any nonstop service to Asia, and it only ranks
19th by international passenger traffic. The airport serves as a major gateway to the Caribbean Islands. CLT covers 5,558 acres (2,249 ha) of land.
</item 34>

<item 35>
Jay M. Robbins
Jay M. Robbins (born December 2, 1945, in Pasadena, California) is an American trainer in thoroughbred horse racing based in California. He is the son of
veterinarian Dr. Jack Robbins, President and founding Director of Oak Tree Racing Association.
</item 35>

<item 36>
Mark Lehner
Mark Lehner is an American archaeologist with more than 30 years of experience excavating in Egypt. He was born in North Dakota in 1950. His approach, as
director of Ancient Egypt Research Associates (AERA), is to conduct interdisciplinary archaeological investigation. Every excavated object is examined by
specialists to create an overall picture of an archaeological site—from the buildings down to the pollen spores. His international team currently runs the Giza
Plateau Mapping Project, excavating and mapping the ancient city of the builders of the Giza pyramid complex, which dates to the fourth dynasty of Egypt. He
discovered that Pyramid G1-a, one of the subsidiary pyramids of the Great Pyramid, belonged to Hetepheres I; it was originally thought to belong to Queen
Meritites I.
</item 36>

<item 37>
Joseph Crockett
Joseph "Joe" William Crockett (February 16, 1905 – July 11, 2001) was an American sport shooter who competed in the 1924 Summer Olympics.
</item 37>

<item 38>
Richard J. Carling
Richard J. Carling (born December 6, 1937), was an American politician who was a Republican member of the Utah House of Representatives and Utah State Senate.
An attorney, he attended the University of Utah where he earned a law degree. He is an avid runner and has run in over 155 races, including over 35 Honolulu
Marathons and 38 consecutive Boston Marathons.
</item 38>

<item 39>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 39>

<item 40>
J. Mark Scearce
J. Mark Scearce was born in Edina, Missouri and grew up in neighboring Kirksville. There he graduated high school in 1979, and attended Northeast Missouri State
University (now Truman State), graduating in 1983. At NMSU he triple-majored in music theory, horn performance, and philosophy & religion.
</item 40>

<item 41>
Josh Flagg
He is an original cast member on the show "Million Dollar Listing Los Angeles" on the Bravo television network. The show follows young real estate agents in Los
Angeles as they sell high-end homes. Flagg has been recognized by "The Wall Street Journal" as one of the top-ranked agents in California and nationally by
sales volume and as a top 25 real estate agent by "The Hollywood Reporter".
</item 41>

<item 42>
Joseph Fort Newton
He was born in Decatur, Texas, the son of a Baptist minister turned attorney. He attended Southern Baptist Seminary, and Harvard University. While at Harvard he
studied under William James. Newton held the honorary degrees of Doctor of Hebrew Literature (Coe College, 1912), Doctor of Divinity (Tufts University, 1919),
Doctor of Humane Letters (Hobart and William Smith Colleges, 1926), and Doctor of Laws (Temple University, 1929).
</item 42>

<item 43>
Jonathan Alder High School
Jonathan Alder High School is an NCA accredited public high school located in Plain City, Ohio. It is the only high school in the Jonathan Alder Local School
District. The school, as well as the district, are named after Jonathan Alder, the first white settler in Madison County.
</item 43>

<item 44>
Full-time
Full - time employment is employment in which a person works a minimum number of hours defined as such by his / her employer. Full - time employment often comes
with benefits that are not typically offered to part - time, temporary, or flexible workers, such as annual leave, sickleave, and health insurance. Part - time
jobs are mistakenly thought by some to not be careers. However, legislation exists to stop employers from discriminating against part - time workers so this
should not be a factor when making decisions on career advancement. They generally pay more than part - time jobs per hour, and this is similarly discriminatory
if the pay decision is based on part - time status as a primary factor. The Fair Labor Standards Act (FLSA) does not define full - time employment or part -
time employment. This is a matter generally to be determined by the employer (US Department of Labor). The definition by employer can vary and is generally
published in a company's Employee Handbook. Companies commonly require from 35 to 40 hours per week to be defined as full - time and therefore eligible for
benefits.
</item 44>

<item 45>
Clay Matthews Jr.
He was also the oldest player to record a sack at 40 years, 282 days. Matthews was one of the first players to negotiate a large contract going into the NFL.
</item 45>

<item 46>
Jeff Yorga
Jeff Yorga (born October 31, 1981 in Moose Jaw, Saskatchewan) was a Canadian Football League offensive lineman for the Toronto Argonauts. He was signed as a
free agent by the Argonauts on February 21, 2006. Prior to joining the Argonauts, Yorga played for the University of Regina Rams and the Regina Thunder.
</item 46>

<item 47>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 47>

<item 48>
Jolly Jack Creek
Jolly Jack Creek is a creek located in British Columbia. The creek flows south into Boundary Creek. This creek was named after local prospector Jolly Jack
Thornton who was the second white settler in the district. This creek is also called "Jolly Creek".
</item 48>

<item 49>
Jamie Gold
Jamie M. Gold (born August 25, 1969) is an American television producer, a talent agent, and poker player, based in Malibu, California. He is known for winning
the 2006 World Series of Poker (WSOP) Main Event and currently divides his time between his activities as president of production for the entertainment company,
Buzznation and poker competition, primarily major tournaments. His 2006 WSOP victory is the fourth largest single payout in poker tournament history.
</item 49>

<item 50>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 50>

<item 51>
Technical Education Center Osceola
The Technical Education Center Osceola (TECO) is an institution in unincorporated Osceola County, Florida, United States designed to train individuals for
entry-level employment and to improve current job skills for employed students. In August 1999 the "Professional And Technical High School (PATHS)" opened on
TECO’s Central Florida campus. PATHS allows high school students from all over the Osceola County School District to take advantage of TECO’s technical
programs.
</item 51>

<item 52>
Gregg Groothuis
Gregg Groothuis (born May 1, 1970) is an American professional wrestler, known by his stage name Jack Bull, who competed in North American independent
promotions including Impact Zone Wrestling, the National Wrestling Alliance and Ultimate Pro Wrestling as well as Japanese promotions HUSTLE, New Japan Pro
Wrestling and Pro Wrestling ZERO1.
</item 52>

<item 53>
Simon Blackburn
He retired as the professor of philosophy at the University of Cambridge in 2011, but remains a distinguished research professor of philosophy at the University
of North Carolina at Chapel Hill, teaching every fall semester. He is also a Fellow of Trinity College, Cambridge, and a member of the professoriate of New
College of the Humanities. He was previously a Fellow of Pembroke College, Oxford and has also taught full-time at the University of North Carolina as an Edna
J. Koury Professor. He is a former president of the Aristotelian Society, having served the 2009–2010 term. He was elected a Fellow of the British Academy in
2002 and a Foreign Honorary Fellow of the American Academy of Arts & Sciences in 2008.
</item 53>

<item 54>
Jimmy John's
Jimmy John's Franchise, LLC Type Privately held company Founded 1983; 34 years ago (1983) Founder Jimmy John Liautaud Headquarters Champaign, Illinois, United
States Number of locations 2,630 (December 2016) Key people James North (CEO) Owner Jimmy John Liautaud, Roark Capital Group Website jimmyjohns.com
</item 54>

<item 55>
Jerald Posman
Jerald Posman is Vice President for Administration and Finance at the City College of New York, a senior college of the City University of New York. Prior to
that, he served most recently as Senior Vice President and COO for six and a half years at York College, City University of New York. He received his
undergraduate degree in English Literature from the City College of New York and MBA from the Harvard Business School, Harvard University.
</item 55>

<item 56>
Mount Olive, Bradley County, Arkansas
Mount Olive is an unincorporated community in Bradley County, Arkansas, United States. It is the location of (or is the nearest community to) Mt. Olive
Rosenwald School, which is located on Bradley Rd. 45 and is listed on the National Register of Historic Places.
</item 56>

<item 57>
Raglan Squire
Raglan Squire, the eldest son of the poet and critic J C (later Sir John) Squire, was born in London and educated at Blundell's School in Tiverton and at St
John's College, Cambridge to read Architecture. Upon graduation Rag spent a year working on building sites, followed by four years working in architects'
offices and studying part-time for his RIBA exams at the Regent Street Polytechnic's evening classes in the early 1930s.
</item 57>

<item 58>
Mary Jo Catlett
Mary Jo Catlett (born September 2, 1938) is an American actress. She is notable for her role as housekeeper Pearl Gallagher on the television sitcom Diff'rent
Strokes, and currently for her role as Mrs. Puff in SpongeBob SquarePants, which she has held since the show's debut.
</item 58>

<item 59>
Ensign Manufacturing Company
Ensign Manufacturing Company, founded as Ensign Car Works in 1872, was a railroad car manufacturing company based in Huntington, West Virginia. In the 1880s and
1890s Ensign's production of wood freight cars made the company one of the three largest sawmill operators in Cabell County. In 1899, Ensign and twelve other
companies were merged to form American Car and Foundry Company.
</item 59>

<item 60>
J. P. Hayes
Hayes was born and raised in Appleton, Wisconsin. He attended the University of Texas at El Paso, where he was a member of the golf team. He majored in
marketing and graduated in 1988. In 1989, he turned professional.
</item 60>

<item 61>
Clement Claiborne Clay
Clement Claiborne Clay (December 13, 1816 – January 3, 1882), also known as C. C. Clay, Jr., was a United States Senator (Democrat) from the state of Alabama
from 1853 to 1861, and a Confederate States Senator from Alabama from 1862 to 1864. His portrait appeared on the Confederate one-dollar note (4th issue and
later).
</item 61>

<item 62>
Warren, Kentucky
Warren is an unincorporated community and coal town in Knox County, Kentucky, United States. It was also known as Cumberland Station.
</item 62>

<item 63>
Omer Léger
He was born in Gardner, Massachusetts and studied at St. Joseph's College in Memramcook, New Brunswick. He became an administrator for the Assomption Mutuelle
insurance company.
</item 63>

<item 64>
Jareb Dauplaise
Jareb Dauplaise (born March 18, 1979) is an American actor. He played Wayne in "The Suite Life of Zack & Cody". He has also appeared in a commercial for the
restaurant El Pollo Loco. Dauplaise stars in the film "The Prankster", playing Blotto.
</item 64>

<item 65>
John Henry, an American Legend
John Henry, an American Legend is a 1965 children's picture book by American author and illustrator Ezra Jack Keats In this book, it shows that John Henry, a
hard working miner tries to beat the steam drill. He used a 20-pound hammer against a steam drill. Whoever won would get 100 dollars and new clothes. In the end
John Henry won the competition, but he also broke inside. He puts his hammer on top of his chest and dies in honor. "A man ain't nothin' but a man".
</item 65>

<item 66>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 66>

<item 67>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 67>

<item 68>
Brigham Young University
In 2009, the university's Marriott School of Management received a No. 5 ranking by BusinessWeek for its undergraduate programs, and its MBA program was ranked
by several sources: No. 22 ranking by BusinessWeek, No. 16 by Forbes, and No. 29 by U.S. News & World Report. Among regional schools the MBA program was ranked
No. 1 by The Wall Street Journal's most recent ranking (2007), and it was ranked No. 92 among business schools worldwide in 2009 by Financial Times. For 2009,
the university's School of Accountancy, which is housed within the Marriott School, received two No. 3 rankings for its undergraduate program—one by Public
Accounting Report and the other by U.S. News & World Report. The same two reporting agencies also ranked the school's MAcc program No. 3 and No. 8 in the
nation, respectively. In 2010, an article in the Wall Street Journal listing institutions whose graduates were the top-rated by recruiters ranked BYU No. 11.
Using 2010 fiscal year data, the Association of University Technology Managers ranked BYU No.
</item 68>

<item 69>
Will Smith
Smith was born on September 25, 1968 in Philadelphia, Pennsylvania, to Caroline (Bright), a Philadelphia school board administrator, and Willard Carroll Smith
Sr., a U.S. Air Force veteran and refrigeration engineer. He grew up in West Philadelphia's Wynnefield neighborhood, and was raised Baptist. He has an elder
sister named Pamela and two younger siblings, twins Harry and Ellen. Smith attended Our Lady of Lourdes, a private Catholic elementary school in Philadelphia.
His parents separated when he was 13, but did not actually divorce until around 2000.Smith attended Overbrook High School. While it has been widely reported
that Smith turned down a scholarship to attend the Massachusetts Institute of Technology (MIT), he never applied to college because he "wanted to rap." Smith
says he was admitted to a "pre-engineering [summer] program" at MIT for high school students, but he did not attend. According to Smith, "My mother, who worked
for the School Board of Philadelphia, had a friend who was the admissions officer at MIT. I had pretty high SAT scores and they needed black kids, so I probably
could have gotten in. But I had no intention of going to college."
</item 69>

<item 70>
Hungry Jack's
Hungry Jack's Pty Ltd is the exclusive Australian master fast food franchise of Burger King Corporation. It is a wholly owned subsidiary of Competitive Foods
Australia, a privately held company owned by Jack Cowin. Hungry Jack's owns and operates or sub-licences all of the Burger King / Hungry Jack's restaurants in
Australia. As the master franchise for the country, the company is responsible for licensing new operators, opening its own stores and performing standards
oversight of franchised locations in that country. With over 390 locations across Australia, Hungry Jack's is the second largest franchise of Burger King in the
world (second to Carrols Corporation).
</item 70>

<item 71>
Natalie Turner
Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in
Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
</item 71>

<item 72>
Ken Hachikian
He received his BA in Economics and MBA from Harvard University. As a financial and operating executive, he worked for 9 years with The Boston Consulting Group,
advising Fortune 1000 companies on corporate, financial and operational strategies. From 1991 to 1994, Hachikian served as President of LINC Scientific Leasing,
Inc., and, from 1983 to 1989, as President and CEO of Wellesley Medical Management, Inc. He is the Board Chairman of the Cambridge Heart, Inc.
</item 72>

<item 73>
Johnson Fry
Johnson Fry (November 21, 1901 – April 7, 1959), nicknamed "Jay", was a Major League Baseball pitcher who played with the Cleveland Indians for one season. He
pitched in one game during the 1923 Cleveland Indians season on August 24, 1923. A single in his only at-bat left him with a rare MLB career batting average of
1.000.
</item 73>

<item 74>
John Holland Group
The John Holland Group is a construction, tunnelling, rail, building and services provider with operations in Australia, New Zealand, South East Asia and the
Middle East. Headquartered in Melbourne, it is a 100% owned subsidiary of China Communications Construction Company, a Chinese state owned enterprise.
</item 74>

<item 75>
Jack P. Shepherd
Jack P. Shepherd Jack Peter Shepherd (1988 - 01 - 14) 14 January 1988 (age 30) Occupation Actor Years active 1999 -- present Employer ITV Known for Role of
David Platt Notable work David Platt in Coronation Street Height 5 ft 6 in (1.68 m) Television Coronation Street (2000 --) Children
</item 75>

<item 76>
J. David Irwin
J. David Irwin (born August 9, 1939 in Minneapolis, Minnesota) is an American engineering educator and author of popular textbooks in electrical engineering and
related areas. He is the Earle C. Williams Eminent Scholar and former Electrical and Computer Engineering Department Head at Auburn University. Irwin is one of
the longest serving Department Heads of Electrical and Computer Engineering (ECE) in the world, having been appointed to lead the (then Electrical Engineering)
Department at Auburn in 1973. He had also served as President of the ECE honor society Eta Kappa Nu; President of the US National Electrical Engineering
Department Head Association; and President of two IEEE technical societies, on Industrial Electronics and on Education.
</item 76>

<item 77>
Margaret Boozer
Margaret A Boozer (born 1966) is an American ceramist and sculpture artist, best known for her clay and ceramic compositions, or landscapes, that focus on the
individuality, history, and geology of the clay used as subject matters.
</item 77>

<item 78>
Clay Hill, Alabama
Clay Hill, also spelled Clayhill, is an unincorporated community in Marengo County, Alabama, United States. Clay Hill was established prior to the American
Civil War. It had a post office at one time, but it no longer exists.
</item 78>

<item 79>
J. Percy Page High School
J. Percy Page High School is a high school located in Edmonton, Alberta, Canada in the southern neighbourhood of Mill Woods. It borders the Catholic High School
of Holy Trinity, and the multi-recreational Mill Woods Park. The school offers many opportunities for students including an Advanced Placement (AP) program, CTS
courses and a Registered Apprenticeship Program (R.A.P.).
</item 79>

<item 80>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 80>

<item 81>
Vern McGrew
McGrew undertook post-graduate study at the University of Texas and later the University of Texas Law School. He signed up for military service from 1954 to
1956. He did not take part in athletics in his later life and instead used his studies to gain a placement at Humble Oil, at which he spent 30 years of his
working life. He retired in the 1980s and lived until the age of 82. He died at Methodist Hospital in Houston.
</item 81>

<item 82>
Clay Matthews Jr.
Matthews was drafted by the Browns out of the University of Southern California with the 12th pick in the first round of the 1978 NFL Draft. Clay was a four -
time Pro Bowler for Cleveland and was a cornerstone of the defense for well over a decade. In 1984, Clay recorded 12.0 sacks. He was present at the infamous
Browns playoff losses known as Red Right 88, The Drive, and The Fumble, that kept some very good teams from appearing in a Super Bowl. One of his most memorable
moments as a Brown was in a playoff game against the Bills on January 6, 1990. Jim Kelly and the high flying Bills offense came to Cleveland for a memorable
shootout. With only seconds left in the 4th quarter and clinging to a 34 - 30 lead, Matthews intercepted a Kelly pass on the Brown's two yard line to seal a
Cleveland victory. After the 1993 season, Clay became an Atlanta Falcon. In 1995 at the age of 39, Matthews started all 16 games for the Falcons.
</item 82>

<item 83>
Lockridge, Iowa
Lockridge is a city in Jefferson County, Iowa, United States. The population was 268 at the 2010 census. Lockridge was one of the communities considered for the
county seat in 1839, but lost out to Fairfield, Iowa.
</item 83>

<item 84>
Jason Hu
Hu attended, then known as Big Tiger. He had relatively low friends, but that didn't matter. All that Jason Hu cared about was success. After graduating from
Taichung Municipal First High School, then known as Chu-jen (居仁, Hanyu Pinyin: Juren) High School, Jason Hu attended National Chengchi University where he
studied in the Diplomatic Studies Department, graduating in 1970. He attended the University of South Carolina from 1971–73 and pursued a master's degree in
international studies but had to withdraw due to his father's ailing health. He later studied in the United Kingdom, first to the University of Southampton,
where he studied International Relations, then to Balliol College, University of Oxford, where he received his PhD in International Relations in 1984.
</item 84>

<item 85>
Jet's Pizza
Jet's America, Inc. (doing business as Jet's Pizza) is an American pizza franchise restaurant. It was founded in 1978 in Sterling Heights, Michigan, and
operates primarily in the state of Michigan.
</item 85>

<item 86>
Rixton Clay Pits
Rixton Clay Pits (also known as Rixton Claypits) is a former clay extraction site in Rixton, near Hollins Green, Warrington, England. Formerly farmland, boulder
clay extraction started in the 1920s for brick making in the adjacent brickworks, and ceased in 1965 - since when it has been allowed to return to nature. It is
now an area of ponds, scrub, woodland and damp grassland. It is owned and managed by Warrington Borough Council as a local amenity.
</item 86>

<item 87>
Clay Center Township, Clay County, Kansas
Clay Center Township is a township in Clay County, Kansas, USA. As of the 2000 census, its population was 368.
</item 87>

<item 88>
Glenn Chadbourne
Glenn Chadbourne attended Lincoln Academy before continuing his education at The Portland School of Art. He also attended the University of Maine at Augusta, as
well as the University of Southern Maine.
</item 88>

<item 89>
Austin Warren
Edward Austin Warren Jr. was born in Waltham, Massachusetts on July 4, 1899 as the elder of two sons by Edward Austin Warren, city alderman of Waltham and
expert butcher, and Nellie Myra Anderson Warren. He attended public grammar school in Ashburnham, Massachusetts and briefly attended Waltham High School, where
he received instruction in Latin and studied Esperanto independently. At the age of thirteen, Warren and his family relocated to a lonely farm in Stow,
Massachusetts. He attended Hale High School and received additional training in Latin; he would later consider this instruction responsible for his classical
major at college.
</item 89>

<item 90>
Jack Clay
A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 -
1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 -
1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director
for eight years.
</item 90>

<item 91>
Mosaic Dallas
Mosaic Dallas, formerly Fidelity Union Life Insurance Building, is a residential development in the City Center District of downtown Dallas, Texas (USA),
adjacent to Thanks-giving Square. The complex is located at 300 North Akard Street, across the street from DART's Akard Station, which serves its , and light
rail lines.
</item 91>

<item 92>
Clive Hale
Clive Hale (1937 – 5 June 2005) was an Australian television news and current affairs presenter on the Australian Broadcasting Corporation (ABC) for 38 years.
</item 92>

<item 93>
Clara Edwards
Clara Edwards (originally Bertha Edwards, Bertha Johnson and then Clara Johnson) is a fictional character on the American television sitcom The Andy Griffith
Show (1960 -- 1968). Clara was portrayed by actress Hope Summers.
</item 93>

<item 94>
University of Pennsylvania v. Equal Employment Opportunity Commission
University of Pennsylvania v. Equal Employment Opportunity Commission, 493 U.S. 182 (1990), is a US labor law case of the US Supreme Court holding neither
common law evidentiary privilege, nor First Amendment academic freedom protects peer review materials that are relevant to charges of racial or sexual
discrimination in tenure decisions.
</item 94>

<item 95>
Hod Lisenbee
Lisenbee was born on September 23, 1898, in Clarksville, Tennessee, to John M. Lisenbee and Sarah Adiline Lisenbee, both of Clarksville, the second of six
children. He attended Southwestern Presbyterian University, now Austin Peay State University in Clarksville, Tennessee, and he was married to Ms. Carrie West, a
nurse graduate student. Together they had two daughters.
</item 95>

<item 96>
Tamborine Mountain State High School
Tamborine Mountain State High School (TMSHS) is a co-educational, state secondary school located on Tamborine Mountain, Queensland, Australia. Education
Queensland has implemented an enrollment catchment area for Tamborine Mountain State High School.
</item 96>

<item 97>
Jolly Jack's Lost Mine
Jolly Jack's Lost Mine is a legend about a hidden placer mine supposed to be located in the Boundary Country of British Columbia. The mine has been written
about by local historians and various magazines. Many have searched for the lost placer mine of Jolly Jack. It is a local legend in the Boundary Country.
</item 97>

<item 98>
Chris Klaus
Christopher W. Klaus (born 1973 in Sarasota, Florida) is an American technology entrepreneur. He was founder and CTO of Internet Security Systems (ISS), a
company which he started in the early 1990s, and then sold to IBM in 2006 for $1.3B. As of 2016, he is the CEO of Kaneva, a game company which he founded in
2004, and also the main financier for multiple business accelerators in the Atlanta area.
</item 98>

<item 99>
American Chamber of Commerce Japan
The American Chamber of Commerce Japan (ACCJ) is a non-profit business organization consisting mainly of executives from American companies. Currently, the ACCJ
has members that represent over 1,000 companies with offices located in Tokyo, Nagoya and Osaka. Working closely with the governments of the United States and
Japan, business organizations and others, the ACCJ actively promotes activities that help achieve its mission of further developing commerce between the United
States and Japan.
</item 99>

<item 100>
Cuyamaca Outdoor School
Opened in 1946, Cuyamaca Outdoor School, the first Outdoor School in California and the only Outdoor School in San Diego County that is certified by ROSS
(Residential Outdoor Science Schools) and COSA (California Outdoor Schools Administration), is owned by San Diego County Office of Education and located in the
Cuyamaca Rancho State Park and Cleveland National Forest in Descanso, California. During the school year students, generally 6th graders, come to learn subjects
related to outdoor education, staying between four and five days. On campus there are several dormitory facilities, a dining hall, multipurpose room, activity
building and infirmary. The construction of several new buildings on campus has been "certified gold" by the U.S. Green Building Council.
</item 100>
=== END ITEM id=4e3714b7bceafe12 ===
