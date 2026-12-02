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

This file has 4 items.

=== ITEM id=835be4b8daf1251c ===
Gold sentences and facts:
Sentence 0: Innocence is a 2013 American horror drama film directed by Hilary Brougher, who co-wrote the film with Tristine Skyler.
  Fact 0.0: Innocence is a 2013 American horror drama film.
  Fact 0.1: Innocence was directed by Hilary Brougher.
  Fact 0.2: Hilary Brougher co-wrote Innocence with Tristine Skyler.
Sentence 1:  The movie stars Sophie Curtis, Kelly Reilly, Graham Phillips, Linus Roache, Sarah Sutherland and Stephanie March.
  Fact 1.0: The movie Innocence stars Sophie Curtis.
  Fact 1.1: The movie Innocence stars Kelly Reilly.
  Fact 1.2: The movie Innocence stars Graham Phillips.
  Fact 1.3: The movie Innocence stars Linus Roache.
  Fact 1.4: The movie Innocence stars Sarah Sutherland.
  Fact 1.5: The movie Innocence stars Stephanie March.
Sentence 2: Stephanie Caroline March (born (1974--) 23, 1974 ) is an American actress.
  Fact 2.0: Stephanie Caroline March was born on 23, 1974.
  Fact 2.1: Stephanie Caroline March is an American actress.
Sentence 3:  She is best known for her role as Alexandra Cabot in the long-running NBC series, "".
  Fact 3.0: Stephanie March is best known for her role as Alexandra Cabot.
  Fact 3.1: The role of Alexandra Cabot was in a long-running NBC series.

Retrieved items:
<item 1>
Kim Johnston Ulrich (born 1955) is an American actress whose television work includes *As the World Turns*, *Werewolf*, *Wings*, and *Highlander: The Series*.
Former actress and singer Anastasia Horne (born 1978) starred in *Kids Incorporated* and *Port Charles*, with her last TV role on *Undressed* in 2000. Stephanie
March (born 1974) is best known for playing Alexandra Cabot on a long-running
</item 1>

<item 2>
Tempestt Bledsoe
Tempestt Bledsoe (born August 1, 1973) is an American actress.

 She is best known for her childhood role as Vanessa Huxtable, the fourth child of Cliff and Clair Huxtable on the long-running NBC sitcom "The Cosby Show"
(1984–92).

 In December 2010, it was announced that Bledsoe would be the host of "Clean House" on the Style Network, replacing long-time host Niecy Nash.

 From September 2012 to February 2013, she was one of the stars of the NBC TV sitcom "Guys with Kids", portraying Marny.
</item 2>

<item 3>
Gloria Garayua
Gloria Garayua (born October 18, 1978 in New York City) is an American film and television actress.

 Garayua made her major film debut in the 2005 comedy film "Fun With Dick and Jane", and is now commonly cast in guest roles on long-running series such as "Six
Feet Under", "Weeds" and "The Shield".

 After being cast in an ongoing role in "Grey's Anatomy", Garayua has played recurring roles in other popular TV shows such as "Cougar Town" and "How to Get
Away with Murder".
</item 3>

<item 4>
Canadian actress Rachelle Lefevre starred in *Big Wolf on Campus*, played Victoria in the first two *Twilight* films, and appeared in *Off the Map*, *A Gifted
Man*, and *Under the Dome*. American actress Gloria Garayua debuted in *Fun with Dick and Jane* and had roles in *Grey’s Anatomy*, *Cougar Town*, and *How to
Get Away with Murder*. Zooey Deschanel’s films include *Almost Famous*, *All
</item 4>

<item 5>
In My Sleep
In My Sleep is a 2010 suspense thriller film written, directed and produced by film director Allen Wolf.

 It stars Philip Winchester, Lacey Chabert, Tim Draxl, Abigail Spencer and Kelly Overton.

 It also features Kirsten Vangsness from Criminal Minds in a cameo role and Tony Hale from Veep in a cameo as well.

 The story is about a massage therapist with chronic insomnia who fears he may have murdered a good friend while sleepwalking.
</item 5>

<item 6>
Tasha Smith is an actress, comedian and model known for Tyler Perry’s *Why Did I Get Married?* films and *For Better or Worse*. S. Epatha Merkerson played *Law
& Order*’s Anita Van Buren in 391 episodes and earned numerous awards. Phylicia Rashad starred as Clair Huxtable on *The Cosby Show* and received Emmy
nominations; Tempestt Bledsoe played Vanessa Huxtable and later hosted *Clean House
</item 6>

<item 7>
Phylicia Rashad (born Phylicia Ayers-Allen on June 19, 1948) is an American actress, singer, and stage director. She is best known as Clair Huxtable on NBC’s
*The Cosby Show* (1984–92), a role that earned her Emmy nominations in 1985 and 1986. At the 2010 NAACP Image Awards, she was dubbed “The Mother” of the
African-American community.
</item 7>

<item 8>
Rachelle Lefevre
Rachelle Lefevre ( ; born February 1, 1979) is a Canadian actress.

 She has starred in the television series "Big Wolf on Campus" and had recurring roles in "What About Brian", "Boston Legal", and "Swingtown".

 She played the vampire Victoria Sutherland in the first two films of the "Twilight" saga, before being replaced by Bryce Dallas Howard in the third
installment, "", due to scheduling conflicts with her role in the film "Barney's Version".

 In 2011, she starred in the ABC medical drama "Off the Map", followed by the CBS series "A Gifted Man" (2011–2012) and "Under the Dome" (2013–2015).
</item 8>

<item 9>
Nancy Schreiber
Nancy Schreiber (born June 27, 1949) is an American cinematographer known for her work on "Chain of Desire", "Dead Beat", "The Celluloid Closet", "November",
and "The Nines".
</item 9>

<item 10>
Tempestt Bledsoe (born August 1, 1973) is an American actress best known for playing Vanessa Huxtable, the fourth child of Cliff and Clair, on NBC’s *The Cosby
Show* (1984–92). She hosted Style Network’s *Clean House* beginning in 2010, replacing Niecy Nash, and played Marny on NBC’s *Guys with Kids* from 2012 to 2013.
</item 10>

<item 11>
Anastasia Horne
Anastasia Nicole "Ana" Horne (born August 5, 1978 in Claremont, California) is a former American actress and singer who has appeared on television and in the
theater.

 Her last television role was "Lori" on the MTV series "Undressed" in 2000.

 She also starred as "Lark Madison-Scanlon" on the daytime soap opera "Port Charles" from 1997 to 1999.

 As a teenager, she was cast as "Ana" on the long-running NBC/The Disney Channel series "Kids Incorporated" from 1984, to 1985, and 1991 to the end of the
series in 1994.
</item 11>

<item 12>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 12>

<item 13>
Amy O’Neill (born 1971) played Amy Szalinski in *Honey, I Shrunk the Kids* (1989) and its 1992 sequel, earning a Young Artist Award nomination. *Rhoda*, Valerie
Harper’s *Mary Tyler Moore Show* spin-off, ran five seasons (1974–78), followed Rhoda back to New York, and won two Golden Globes and two Emmys. Allison Miller
(born 1985) starred in *K
</item 13>

<item 14>
Kim Johnston Ulrich
Kim Johnston Ulrich (born March 24, 1955) is an American actress.

 From 1983 to 1986, Ulrich played the role of Diana McColl on "As the World Turns".

 In 1988, she guest-starred in two episodes of "Werewolf".

 In 1990, Ulrich appeared on the TV series "Wings" as Carol, Brian's ex-wife.

 In 1993, Ulrich appeared in the pilot episode of "" as Dr. Antoinette Baines, a villainous scientist.

 She appeared in a third season episode of "Highlander: The Series" in 1995.

 She appeared in the first episode of season 4 of "" as a conniving wife in "Murder by Friendly Fire" in 1996.
</item 14>

<item 15>
Zooey Deschanel filmography
American actress Zooey Deschanel made her film debut in the 1999 comedy feature "Mumford".

 She went on to gained public attention by co-starred in the comedy-drama "Almost Famous" (2000), the independent drama "Manic" (2001), opposite Joseph
Gordon-Levitt, and the comedy-drama "The Good Girl" (2002).

 She landed her first major role as a 18-year-old virgin in the romantic drama "All the Real Girls" (2003), for which she was nominated for an Independent
Spirit Award for Best Female Lead.

 Deschanel's biggest commercial success, as of 2017, came with the Christmas-fantasy film "Elf" (also in 2003), which grossed over $220 million worldwide.
</item 15>

<item 16>
Allison Miller
Allison Miller (born September 2, 1985) is an American actress.

 She is best known for playing Michelle Benjamin on the NBC series "Kings", Skye Tate on the Fox series "Terra Nova", and Carrie on the NBC series "Go On".

 She starred as Laura Larson on the Syfy television series "Incorporated".
</item 16>

<item 17>
Innocence (2013 film)
Innocence is a 2013 American horror drama film directed by Hilary Brougher, who co-wrote the film with Tristine Skyler.

 The movie is based on the 2000 novel of the same name by Jane Mendelsohn.

 It had its world premiere on 26 October, 2013 at the Austin Film Festival and received a limited theatrical release in the United States on 5 September, 2014.

 The movie stars Sophie Curtis, Kelly Reilly, Graham Phillips, Linus Roache, Sarah Sutherland and Stephanie March.
</item 17>

<item 18>
Stephanie March
Stephanie Caroline March (born (1974--) 23, 1974 ) is an American actress.

 She is best known for her role as Alexandra Cabot in the long-running NBC series, "".
</item 18>

<item 19>
Conviction (2006 TV series)
Conviction is an American television drama on NBC that debuted as a mid-season replacement on Friday, March 3, 2006.

 The cast includes Stephanie March reprising her "" role as Alexandra Cabot.

 In the series, Cabot returns to New York City and becomes a Bureau Chief ADA supervising a group of young but talented assistant district attorneys after a
stint in the Witness Protection Program.

 Other cast members include Eric Balfour, Anson Mount, Jordan Bridges, Julianne Nicholson, Milena Govich, and J. August Richards.
</item 19>

<item 20>
S. Epatha Merkerson (born November 28, 1952) is an American film, stage, and television actress. She is best known for playing Lieutenant Anita Van Buren on
NBC’s *Law & Order* from 1993 to 2010, appearing in 391 episodes—the most of any cast member. Her honors include a Golden Globe, Emmy, SAG Award, Obie Award,
four NAACP Image Awards, and two Tony nominations.
</item 20>
=== END ITEM id=835be4b8daf1251c ===

=== ITEM id=320036c31c3c2e0f ===
Gold sentences and facts:
Sentence 0: Saddle Rock Elementary School or simply "Saddle Rock" is an elementary school, comprising grades Kindergarten through 5.
  Fact 0.0: Saddle Rock Elementary School is also called Saddle Rock.
  Fact 0.1: Saddle Rock Elementary School is an elementary school.
  Fact 0.2: Saddle Rock Elementary School comprises grades Kindergarten through 5.
Sentence 1:  It is a public school located in Great Neck, New York, USA as part of the Great Neck School District.
  Fact 1.0: Saddle Rock Elementary School is a public school.
  Fact 1.1: Saddle Rock Elementary School is located in Great Neck, New York, USA.
  Fact 1.2: Saddle Rock Elementary School is part of the Great Neck School District.
Sentence 2: The Great Neck School District is a comprehensive community public school district primarily serving students in Great Neck, New York.
  Fact 2.0: The Great Neck School District is a comprehensive community public school district.
  Fact 2.1: The Great Neck School District primarily serves students in Great Neck, New York.
Sentence 3:  It is Union Free School District Number 7 in the Town of North Hempstead, Nassau County, New York, United States, on Long Island.
  Fact 3.0: The Great Neck School District is Union Free School District Number 7.
  Fact 3.1: The Great Neck School District is in the Town of North Hempstead.
  Fact 3.2: The Great Neck School District is in Nassau County, New York, United States.
  Fact 3.3: The Great Neck School District is on Long Island.

Retrieved items:
<item 1>
Ridgefield Park station
Ridgefield Park Station, also known as West Shore Station, was railroad station in Ridgefield Park, New Jersey at the foot of Mount Vernon Street served by the
New York, Susquehanna and Western Railroad (NYSW) and the West Shore Railroad, a division of New York Central (NYCRR) The New York, Ontario and Western Railway
(NYO&W) had running rights along the West Shore and sometimes stopped at Ridgefield Park.

 First opened in 1883 it was one of three passenger stations in the village, the others being the Little Ferry Station to the south and Westview Station to the
north.

 The station house, built at a cost $100,000 opened in 1927.

 Southbound service crossed Overpeck Creek and continued to terminals on the Hudson River waterfront where there was connecting ferry service across the Hudson
River to Manhattan.

 Northbound near Bogota the parallel NYSW and West Shore lines diverge and continue into northern New Jersey, Pennsylviania, and upstate New York.

 Passenger service ended in 1966.
</item 1>

<item 2>
Riverton, New York
However, only a small portion of this was built along Scottsville-West Henrietta Rd.

 Created as part of the community were Riverton Knolls, a moderately priced townhouse subdivision, the Riverton Golf Club, a small 9-hole golf course, and the
Riverton Park, which included a playground, baseball diamond, river front benches, walking trail, and a volleyball court.

 Also nestled in a bend in the Genesee was a 28 acre forested nature park.
</item 2>

<item 3>
Great Neck School District
The Great Neck School District is a comprehensive community public school district primarily serving students in Great Neck, New York.

 It also serves students in some parts of Manhasset and New Hyde Park.

 It is Union Free School District Number 7 in the Town of North Hempstead, Nassau County, New York, United States, on Long Island.
</item 3>

<item 4>
New Jersey Japanese School
The New Jersey Japanese School (ニュージャージー日本人学校 , "Nyūjājī Nihonjin Gakkō" , NJJS) is a Japanese school located in Oakland, New Jersey, United States in the New
York City metropolitan area.

 It is one of the two Japanese day schools operated by the Japanese Educational Institute of New York (JEI; ニューヨーク日本人教育審議会 "Nyūyōku Nihonjin Kyōiku Shingi
Kai"), a nonprofit organization which also operates two Japanese weekend school systems in the New York City area.
</item 4>

<item 5>
Saddle Rock Elementary School
Saddle Rock Elementary School or simply "Saddle Rock" is an elementary school, comprising grades Kindergarten through 5.

 It is a public school located in Great Neck, New York, USA as part of the Great Neck School District.

 The school has been recognized by the Blue Ribbon Schools Program.
</item 5>

<item 6>
Old Country Road
Old Country Road is a major east–west thoroughfare through central Nassau County and extending into western Suffolk County on Long Island, New York.

 It serves many of the major shopping centers in central Nassau County including Roosevelt Field Mall.

 The road also forms part of the border between the towns of Hempstead and North Hempstead.

 In Nassau County, Old Country Road is county-maintained as the unsigned County Route 25 (CR 25) west of Round Swamp Road.
</item 6>

<item 7>
St. Mary's High School (Manhasset, New York)
Saint Mary's High School is a private Catholic high school in Manhasset, New York.

 St. Mary's parish is part of the Roman Catholic Diocese of Rockville Centre yet the High School serves families of the Roman Catholic Archdiocese of New York,
the Diocese of Brooklyn and the Diocese of Rockville Centre.

 It is located off Northern Boulevard at 51 Clapham Avenue, Manhasset, near the Miracle Mile.

 St. Mary's Men's Varsity Ice Hockey is the all-time leader in State Championships.
</item 7>

<item 8>
East Lyme High School
East Lyme High School is a high school located in the Flanders Village region of East Lyme, Connecticut.

 It is operated by East Lyme Public Schools.

 The mascot is Sven the Viking.

 Students from the town of Salem, Connecticut in grades 9 through 12 attend high school in East Lyme (as they have no high school of their own); this will be
the case until at least 2016 when the current co-op agreement between the two towns expires.
</item 8>

<item 9>
Burbank School District 111
Burbank School District 111 is an elementary school district located in Burbank, a Chicago suburb just south of Chicago Midway International Airport in Cook
County, Illinois.

 There are seven elementary schools in District 111.

 They are all kindergarten through sixth grade and located within the city of Burbank.

 The elementary schools are: Luther Burbank Elementary School under direction of principal Robert Mocek, principal Marian Stockhausen's Richard Byrd Elementary
School, Jacqueline Kennedy Elementary School under direction of principal Charles Roza, principal Mark Antkiewicz's Rosa Maddock Elementary School, principal
Patricia Donaghue's Frances McCord Elementary School, principal Mary Anne Sheehan's Edward J. Tobin Elementary School, which was reopened in 2007 after being
rebuilt, and principal Mary Rein's Harry Fry Elementary School, which closed after the 2003-2004 school year and reopened during the 2009-2010 school year.

 Graduates from all these elementary schools move on to Liberty Junior High School, which is under direction of principal Jim Martin.

 The district superintendent is Carol Kunst.
</item 9>

<item 10>
Village School (Great Neck, New York)
Village School (also known as VS) is an American long-established public alternative school.

 It is a member of Coalition of Essential Schools and is located in the village of Great Neck, New York, serving students in grades 8 through 12.

 Village School is one of three high schools in the Great Neck School District, which includes Great Neck North High School and Great Neck South High School.

 Village School offers its 39 students an outdoor education program, college preparatory program, and inclusion of students with disabilities.
</item 10>

<item 11>
St. John's High School (South Carolina)
St. John's High School (SJHS) is a senior high school on Johns Island, South Carolina.

 It is a part of the Charleston County School District.

 St. John's is home to approximately 300 students and 30 faculty and staff.

 St. John's school mascot is The Mighty Islanders, sporting royal blue and maroon as the school colors.

 St. John's offers Advanced Placement and dual credit courses totaling at over 30 hours of offered college credit, as well as 3 career academies in Hospitality
and Tourism, Computer Science, and Culinary Arts.

 St. John's competes at the A level in football, volleyball, basketball (boys and girls), wrestling, soccer, track, baseball, and softball.

 The Islanders also offer marching band, agriculture and green house, weightlifting, competitive academic team, and student council.
</item 11>

<item 12>
Miracle Mile (Manhasset)
The Miracle Mile is a prominent shopping district in Manhasset on the North Shore of Long Island in Nassau County, New York.

 The area along Northern Boulevard is well known for its high-end premium open-air shopping center, the Americana Manhasset.
</item 12>

<item 13>
Ellendale, Delaware
Ellendale is a town in Sussex County, Delaware, United States.

 The population was 381 at the 2010 census, an increase of 16.5% since 2000.

 It is part of the Salisbury, Maryland-Delaware Metropolitan Statistical Area.

 Ellendale is the "Gateway to Delaware's Resort Beaches" because it is the town located on U.S. Highway 113, the resort area's westernmost border, and Delaware
Route 16, the resort area's northernmost border with the eastern border being the Delaware Bay and Atlantic Ocean and the southern border being the state line
with Maryland.

 Ellendale is home to the Philadelphia Bible College and the Harbor Christian Academy.
</item 13>

<item 14>
Grand Central Parkway
The Grand Central Parkway (GCP) is a 14.61-mile (23.51 km) long parkway that stretches from the Triborough Bridge in New York City to Nassau County on Long
Island.

 At the Queens–Nassau border, it becomes the Northern State Parkway, which runs across the northern part of Long Island through Nassau County and into Suffolk
County, where it ends in Hauppauge.

 The westernmost stretch (from the Triborough Bridge to exit 4) also carries a short stretch of Interstate 278 (I-278).

 The parkway runs through Queens and passes the Cross Island Parkway, Long Island Expressway, LaGuardia Airport and Citi Field, home of the New York Mets.

 The parkway is designated New York State Route 907M (NY 907M), an unsigned reference route.

 Despite its name, the Grand Central Parkway was not named after Grand Central Terminal.
</item 14>

<item 15>
Floral Park, New York
Floral Park is an incorporated village in Nassau County, New York, United States, on Long Island.

 The neighborhood of Floral Park in the New York City borough of Queens, is adjacent to the village.

 The village is at the western border of Nassau County, and is located mainly in the Town of Hempstead, while the section north of Jericho Turnpike is within
the Town of North Hempstead.

 The population as of the US Census of 2010 is 15,863.
</item 15>

<item 16>
Cayuga Secondary School
Cayuga Secondary School is a secondary school located at 70 Highway 54, Cayuga, Ontario, Canada.

 It is part of the Grand Erie District School Board.

 Cayuga Secondary School opened in 1963 under the name Cayuga Technical and Commercial High School since it did not offer a grade 13 program.

 It earned secondary school status in 1970.

 The students come from J. L. Mitchener, Rainham Central, Seneca Central Seneca Unity and Oneida Central public schools, Caledonia as well as some students from
the Six Nations Reserve and from the Catholic elementary school St. Stephen's.

 The school currently has about 600 students enrolled.

 It is the home of the Warriors Football Team, The team has currently joined "Forces" With one of its two rivals(Hagersville/McKinnon) Hagersville.

 After a previous coach left after the 2015 season the two schools contacted one another and became the "Warricanes"
</item 16>

<item 17>
North Boone Community Unit School District 200
The current principal is Matt Klett.

 All students who graduate from one of the district elementary schools will consolidate at the fifth grade in one school, called North Boone Upper Elementary
School, whose principal is Mike Greenlee;all students move on to North Boone Middle School, headed by Jeremiah Auble, which educates those in grades seven and
eight.

 The last leg of education this district can provide is to those from grade nine to grade twelve; the facility is called North Boone High School, whose
principal is named Jacob Hubert.

 The current superintendent is Steven Baule.

 The mascot of the district high school is the Viking.
</item 17>

<item 18>
Great Neck, New York
Great Neck is a region on Long Island, New York, that covers a peninsula on the North Shore of Long Island, which includes the villages of Great Neck, Great
Neck Estates, Great Neck Plaza, and others, as well as an area south of the peninsula near Lake Success and the border territory of Queens.

 The incorporated village of Great Neck had a population of 9,989 at the 2010 census, while the larger Great Neck area comprises a residential community of some
40,000 people in nine villages and hamlets in the town of North Hempstead, of which Great Neck is the northwestern quadrant.

 Great Neck has five ZIP Codes (11020–11024), and one school district.
</item 18>

<item 19>
New York State Route 108
New York State Route 108 (NY 108) is a 1.72 mi north–south state highway located on the Suffolk County side of the Suffolk–Nassau county line on Long Island,
New York, in the United States.

 It is a spur route connecting NY 25A in Cold Spring Harbor to the Cold Spring Harbor station on the Long Island Rail Road's Port Jefferson Branch via Harbor
Road.

 Harbor Road terminates at an intersection with Woodbury Road, on the Nassau County line, which carries County Route 11 to the east and unsigned County Route 12
to the west.

 NY 108, assigned in the early 1930s, is the shortest state highway on Long Island.
</item 19>

<item 20>
New Rochelle Harbor (Long Island Sound)
New Rochelle Harbor is the name of a harbor located along Long Island Sound in the city of New Rochelle in Westchester County, New York.

 The Davenport Neck peninsula off the mainland divides New Rochelle's waterfront into two bays; the westerly referred to as New Rochelle Harbor and the easterly
as Echo Bay.
</item 20>
=== END ITEM id=320036c31c3c2e0f ===

=== ITEM id=d2a9f52127fa48db ===
Gold sentences and facts:
Sentence 0: Margaret Landon (September 7, 1903 – December 4, 1993) was an American writer best remembered for "Anna and the King of Siam", her best-selling 1944 novel of the life of Anna Leonowens which eventually sold over a million copies and was translated into more than twenty languages.
  Fact 0.0: Margaret Landon was born September 7, 1903.
  Fact 0.1: Margaret Landon died December 4, 1993.
  Fact 0.2: Margaret Landon was an American writer.
  Fact 0.3: Margaret Landon is best remembered for 'Anna and the King of Siam'.
  Fact 0.4: 'Anna and the King of Siam' is Margaret Landon's best-selling novel, published in 1944.
  Fact 0.5: 'Anna and the King of Siam' is a novel about the life of Anna Leonowens.
  Fact 0.6: 'Anna and the King of Siam' eventually sold over a million copies.
  Fact 0.7: 'Anna and the King of Siam' was translated into more than twenty languages.
Sentence 1:  In 1950, Landon sold the musical play rights to Richard Rodgers and Oscar Hammerstein II, who created the musical "The King and I" from her book.
  Fact 1.0: In 1950, Margaret Landon sold the musical play rights to Richard Rodgers and Oscar Hammerstein II.
  Fact 1.1: Richard Rodgers and Oscar Hammerstein II created the musical 'The King and I' from Margaret Landon's book.
Sentence 2:  A later work, "Never Dies the Dream", appeared in 1949.
  Fact 2.0: 'Never Dies the Dream' is a later work.
  Fact 2.1: 'Never Dies the Dream' appeared in 1949.
Sentence 3: Dame Elizabeth Rosemond Taylor, DBE (February 27, 1932 – March 23, 2011) was a British-American actress, businesswoman, and humanitarian.
  Fact 3.0: Dame Elizabeth Rosemond Taylor, DBE, was born February 27, 1932.
  Fact 3.1: Dame Elizabeth Rosemond Taylor, DBE, died March 23, 2011.
  Fact 3.2: Dame Elizabeth Rosemond Taylor was a British-American actress.
  Fact 3.3: Dame Elizabeth Rosemond Taylor was a businesswoman.
  Fact 3.4: Dame Elizabeth Rosemond Taylor was a humanitarian.
Sentence 4:  She began her career as a child actress in the early 1940s, and was one of the most popular stars of classical Hollywood cinema in the 1950s.
  Fact 4.0: Elizabeth Taylor began her career as a child actress in the early 1940s.
  Fact 4.1: Elizabeth Taylor was one of the most popular stars of classical Hollywood cinema in the 1950s.
Sentence 5:  She continued her career successfully into the 1960s, and remained a well known public figure for the rest of her life.
  Fact 5.0: Elizabeth Taylor continued her career successfully into the 1960s.
  Fact 5.1: Elizabeth Taylor remained a well known public figure for the rest of her life.
Sentence 6:  In 1999, the American Film Institute named her the seventh-greatest female screen legend.
  Fact 6.0: In 1999, the American Film Institute named Elizabeth Taylor the seventh-greatest female screen legend.

Retrieved items:
<item 1>
Mary Elizabeth Bliss
Mary Elizabeth "Betty" Taylor Bliss Dandridge, born Mary Elizabeth Taylor (April 20, 1824 – July 25, 1909), was the youngest of the three surviving daughters of
President Zachary Taylor (1849-1850) and Margaret Mackall Smith Taylor.
</item 1>

<item 2>
Elizabeth Taylor
Dame Elizabeth Rosemond Taylor, DBE (February 27, 1932 – March 23, 2011) was a British-American actress, businesswoman, and humanitarian.

 She began her career as a child actress in the early 1940s, and was one of the most popular stars of classical Hollywood cinema in the 1950s.

 She continued her career successfully into the 1960s, and remained a well known public figure for the rest of her life.

 In 1999, the American Film Institute named her the seventh-greatest female screen legend.
</item 2>

<item 3>
Margaret Landon
Margaret Landon (September 7, 1903 – December 4, 1993) was an American writer best remembered for "Anna and the King of Siam", her best-selling 1944 novel of
the life of Anna Leonowens which eventually sold over a million copies and was translated into more than twenty languages.

 In 1950, Landon sold the musical play rights to Richard Rodgers and Oscar Hammerstein II, who created the musical "The King and I" from her book.

 A later work, "Never Dies the Dream", appeared in 1949.
</item 3>

<item 4>
These Old Broads
These Old Broads is a 2001 television film written by Carrie Fisher and starring her mother Debbie Reynolds, as well as Shirley MacLaine, Joan Collins, and
Elizabeth Taylor in her final film role.

 In a 2001 BBC "Omnibus" documentary about Elizabeth Taylor, Shirley MacLaine says that Julie Andrews and Lauren Bacall were originally planned to be in the
movie.

 The role of Miriam Hodges was originally offered to June Allyson.
</item 4>

<item 5>
Annette D'Agostino Lloyd
Annette Marie Lloyd (née D'Agostino; born August 8, 1962, Staten Island, New York) is a silent film historian and author of numerous books on silent film and
television, particularly on the life and works of actor Harold Lloyd.
</item 5>

<item 6>
Anna and the King of Siam (film)
Anna and the King of Siam is a 1946 drama film directed by John Cromwell.

 An adaptation of the 1944 novel of the same name by Margaret Landon, it was based on the fictionalized diaries of Anna Leonowens, an Anglo-Indian woman who
claimed to be British and became governess in the Royal Court of Siam (now modern Thailand) during the 1860s.

 Darryl F. Zanuck read Landon's book in galleys and immediately bought the film rights.
</item 6>

<item 7>
Cate Blanchett
Catherine Elise Blanchett, {'1': ", '2': ", '3': ", '4': "} ( ; born 14 May 1969) is an Australian actress and theatre director.

 She has received international acclaim and many accolades, including two Academy Awards, three Golden Globe Awards, three BAFTA Awards, six AACTA Awards, and
three Screen Actors Guild Awards. Blanchett came to international attention for her role as Elizabeth I of England in Shekhar Kapur's 1998 film "Elizabeth", for
which she won the BAFTA Award for Best Actress, the Golden Globe Award, and earned her first Academy Award for Best Actress nomination.

 Her portrayal of Katharine Hepburn in Martin Scorsese's 2004 film "The Aviator" brought her critical acclaim and many accolades, including the Academy Award
for Best Actress in a Supporting Role, making her the only actor to win an Oscar for portraying another Oscar-winning actor.

 In 2013, she starred as Jasmine Francis in Woody Allen's "Blue Jasmine", for which she won numerous accolades including the Academy Award for Best Actress.
</item 7>

<item 8>
Elizabeth Michael
Elizabeth Michael (Lulu) is a Tanzanian actress.

 In 2013, she won the Zanzibar International Film Festival award for Best Actress.

 She also won 2016 Africa Magic Viewers Choice Awards for Best Movie Eastern Africa.

.

In August 2017, Africa Youth Awards named her among the 100 Most Influential Young Africans
</item 8>

<item 9>
Mavis Taylor
Mavis Taylor (1915 – 14 March 2007) was an Australian who was named an Australian Living Treasure for her humanitarian work for the people of East Timor in her
later years.
</item 9>

<item 10>
Kate Winslet filmography
Kate Winslet is a British actress and singer who has appeared in numerous films and television series.

 Her film debut was as Juliet Hulme in the 1994 film "Heavenly Creatures".

 She went on to appear in the later 1990s films "Sense and Sensibility" as Marianne Dashwood (1995), which earned her a nomination for the Academy Award for
Best Supporting Actress, "Jude" as Sue Bridehead (1996), "Hamlet" as Ophelia (1996) and "Titanic" as Rose DeWitt Bukater (1997).

 For her role in "Titanic", it earned her Best Actress nominations for an Academy Award, Golden Globe and Screen Actors Guild Award.
</item 10>

<item 11>
Anna and the King of Siam (novel)
Anna and the King is a 1944 semi-fictionalized biographical novel by Margaret Landon.
</item 11>

<item 12>
Cher filmography
Throughout her acting career, Cher has mainly in comedy, drama, and romance films.

 She has appeared in thirteen films, including two as a cameo.

 She has also appeared in one starring theater role, numerous television commercials and directed a piece of the motion picture "If These Walls Could Talk" in
1996 and some of her music videos of the Geffen-era in late 1980s and in early 1990s.

 Cher has starred in various international television commercials, as well as high-profile print advertising for Lori Davis (1992).

 Before she started her film career, she had a couple of hits in the 1960s, as a solo artist, and with her ex-husband Sonny Bono as the couple Sonny & Cher.
</item 12>

<item 13>
At Land
At Land (1944) is a 15-minute silent experimental film written, directed by, and starring Maya Deren.

 It has a dream-like narrative in which a woman, played by Deren, is washed up on a beach and goes on a strange journey encountering other people and other
versions of herself.

 Deren once said that the film is about the struggle to maintain one's personal identity.
</item 13>

<item 14>
Laura Bayley
Laura Eugenia Bayley (1864 – 1938) was a British actress and filmmaker, active in the Brighton School of early cinema pioneers.

 Born in Ramsgate, Bayley performed onstage in Victorian burlesques, revues, and pantomimes, often with her three sisters.

 After marrying the showman George Albert Smith, she entered the world of early experiments with motion picture film; she played main roles in many of the most
important films Smith made between 1897 and 1903, including "The Kiss in the Tunnel" (1899) and "Mary Jane's Mishap" (1903).
</item 14>

<item 15>
The Taming of the Shrew (1929 film)
The Taming of the Shrew (1929) is the first sound film adaptation of the Shakespearean play of the same name.

 The movie was directed by Sam Taylor, adapted by Taylor from William Shakespeare's play, and stars Mary Pickford and her husband Douglas Fairbanks.
</item 15>

<item 16>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 16>

<item 17>
Dash and Lilly
Dash and Lilly is a 1999 Emmy and Golden Globe Award-nominated biographical television film about writers Dashiell Hammett and Lillian Hellman.

 The film was directed by actress Kathy Bates and written by Jerrold L. Ludwig.

 It stars Sam Shepard and Judy Davis.
</item 17>

<item 18>
Sam Taylor (director)
Sam Taylor (August 13, 1895, New York City – March 6, 1958, Santa Monica) was a film director, screenwriter, and producer, most active in the silent film era.

 Taylor is best known for his comedic directorial work with Harold Lloyd and Mary Pickford, and also later worked with Laurel and Hardy.
</item 18>

<item 19>
Clare Taylor
Clare Elizabeth Taylor MBE (born 22 May 1965) is an English sportswoman, the first woman to have played on a World Cup team in both cricket and football.

 She represented England at both cricket, as a member of the winning World Cup cricket team in 1993, and football (World Cup 1995).

 She was awarded the MBE in the Queen's Birthday Honours in 2000 for her services to women’s sport.

 Taylor attended Moor End High School and still has her name on the athletics records board.
</item 19>

<item 20>
Krupp Diamond
The Elizabeth Taylor Diamond, formerly known as the Krupp Diamond, is a 33.19 carat diamond that was bought by Richard Burton for his wife, Elizabeth Taylor in
1968.

 The Krupp diamond was one of a number of significant pieces of jewellery owned by Taylor, her collection also included the 68 carat Taylor–Burton Diamond,
which was bought by the couple in 1969.

 The Krupp diamond was sold by Taylor's estate in 2011 for $8.8 million.
</item 20>
=== END ITEM id=d2a9f52127fa48db ===

=== ITEM id=a402389b313e816e ===
Gold sentences and facts:
Sentence 0: The uvea is the vascular middle layer of the eye . It is traditionally divided into three areas , from front to back , the :
  Fact 0.0: The uvea is the vascular middle layer of the eye.
  Fact 0.1: The uvea is traditionally divided into three areas.
  Fact 0.2: The three areas of the uvea are divided from front to back.

Retrieved items:
<item 1>
Retina
Parasol cell , Bistratified cell , Giant retina ganglion cells , Photosensitive ganglion cell ) → Diencephalon : P cell , M cell , K cell , Muller glia Other
Macula Perifoveal area Parafoveal area Fovea Foveal avascular zone Foveola Optic disc Optic cup Ora serrata Anatomical regions of the eye Anterior segment
Adnexa Fibrous tunic Anterior chamber Aqueous humour Iris Posterior chamber Ciliary body Lens Capsule of lens Zonule of Zinn Posterior segment Vitreous chamber
Vitreous body Retina Choroid Other Keratocytes Ocular immune system Optical coherence tomography Eye care professional Eye disease Refractive error
Accommodation Physiological Optics Visual perception Optical illusions List of optical illusions Afterimage Barberpole Bezold Blivet Café wall Cornsweet
Delboeuf Ebbinghaus Ehrenstein Flash lag Fraser spiral Grid Hering Jastrow Mach McCollough Müller - Lyer Necker Orbison Penrose stairs triangle Peripheral drift
Poggendorff Ponzo Rubin Sander Schroeder Ternus Vertical -- horizontal White 's Wundt Zöllner Related Auditory Tactile
</item 1>

<item 2>
Retina
At each synaptic stage there are also laterally connecting horizontal and amacrine cells . The optic nerve is a central tract of many axons of ganglion cells
connecting primarily to the lateral geniculate body , a visual relay station in the diencephalon ( the rear of the forebrain ) . It also projects to the
superior colliculus , the suprachiasmatic nucleus , and the nucleus of the optic tract . It passes through the other layers , creating the optic disc in
primates . Additional structures , not directly associated with vision , are found as outgrowths of the retina in some vertebrate groups . In birds , the pecten
is a vascular structure of complex shape that projects from the retina into the vitreous humour ; it supplies oxygen and nutrients to the eye , and may also aid
in vision . Reptiles have a similar , but much simpler , structure . In adult humans , the entire retina is approximately 72 % of a sphere about 22 mm in
diameter . The entire retina contains about 7 million cones and 75 to 150 million rods .
</item 2>

<item 3>
Uvea
( The cornea has no adjacent blood vessels and is oxygenated by direct gas exchange with the environment . ) Light absorption : the uvea improves the contrast
of the retinal image by reducing reflected light within the eye ( analogous to the black paint inside a camera ) , and also absorbs outside light transmitted
through the sclera , which is not fully opaque . In addition some uveal regions have special functions of great importance , including secretion of the aqueous
humour by the ciliary processes , control of accommodation ( focus ) by the ciliary body , and optimisation of retinal illumination by the iris 's control over
the pupil . Many of these functions are under the control of the autonomic nervous system . Pharmacology ( edit ) The pupil provides a visible example of the
neural feedback control in the body . This is subserved by a balance between the antagonistic sympathetic and parasympathetic divisions of the autonomic nervous
system . Informal pharmacological experiments have been performed on the pupil for centuries , since the pupil is readily visible , and its size can be readily
altered by applying drugs -- even crude plant extracts -- to the cornea .
</item 3>

<item 4>
Uvea
uva , grape ) , also called the uveal layer , uveal coat , uveal tract , or vascular tunic , is the pigmented middle of the three concentric layers that make up
an eye . The name is possibly a reference to its reddish - blue or almost black colour , wrinkled appearance and grape - like size and shape when stripped
intact from a cadaveric eye . Its use as a technical term in anatomy and ophthalmology is relatively modern . Contents ( hide ) 1 Structure 1.1 Regions 2
Function 3 Pharmacology 4 Immunology 5 Clinical significance 6 References 7 External links Structure ( edit ) Regions ( edit ) The uvea is the vascular middle
layer of the eye . It is traditionally divided into three areas , from front to back , the : Iris Ciliary body Choroid Function ( edit ) The prime functions of
the uveal tract as a unit are : Nutrition and gas exchange : uveal vessels directly perfuse the ciliary body and iris , to support their metabolic needs , and
indirectly supply diffusible nutrients to the outer retina , sclera , and lens , which lack any intrinsic blood supply .
</item 4>

<item 5>
Retina
Inner nuclear layer -- contains the nuclei and surrounding cell bodies ( perikarya ) of the amacrine cells , bipolar cells , and horizontal cells . Outer
plexiform layer -- projections of rods and cones ending in the rod spherule and cone pedicle , respectively . These make synapses with dendrites of bipolar
cells . In the macular region , this is known as the Fiber layer of Henle . Outer nuclear layer -- cell bodies of rods and cones . External limiting membrane --
layer that separates the inner segment portions of the photoreceptors from their cell nucleus . Layer of rods and cones -- layer of rod cells and cone cells .
Retinal pigment epithelium -- single layer of cuboidal cells ( with extrusions not shown in diagram ) . This is closest to the choroid . These layers can be
grouped into 4 main processing stages : photoreception ; transmission to bipolar cells ; transmission to ganglion cells , which also contain photoreceptors ,
the photosensitive ganglion cells ; and transmission along the optic nerve . At each synaptic stage there are also laterally connecting horizontal and amacrine
cells .
</item 5>

<item 6>
Retina
In addition , the eye and the visual system can be routinely and easily monitored for visual function and retinal structural changes after injections with
noninvasive advanced technology , such as visual acuities , contrast sensitivity , fundus auto - fluorescence ( FAF ) , dark - adapted visual thresholds ,
vascular diameters , pupillometry , electroretinography ( ERG ) , multifocal ERG and optical coherence tomography ( OCT ) . This strategy is effective against a
number of retinal diseases that have been studied , including neovascular diseases that are features of age - related macular degeneration , diabetic
retinopathy and retinopathy of prematurity . Since the regulation of vascularization in the mature retina involves a balance between endogenous positive growth
factors , such as vascular endothelial growth factor ( VEGF ) and inhibitors of angiogenesis , such as pigment epithelium - derived factor ( PEDF ) , rAAV -
mediated expression of PEDF , angiostatin , and the soluble VEGF receptor sFlt - 1 , which are all antiangiogenic proteins , have been shown to reduce aberrant
vessel formation in animal models .
</item 6>

<item 7>
Retina
The optic disc is at right , and the macula lutea is near the centre . The retina is stratified into distinct layers , each containing specific cell types or
cellular compartments that have metabolisms with different nutritional requirements . To satisfy these requirements , the ophthalmic artery bifurcates and
supplies the retina via two distinct vascular networks : the choroidal network , which supplies the choroid and the outer retina , and the retinal network ,
which supplies the retina 's inner layer . Circulatory mechanisms ( edit ) At first glance , one may think that the vertebrate retina is `` wired wrongly '' or
`` badly designed '' ; but in fact , the retina could not function if it were not inverted . The photoreceptor layer must be embedded in the retinal pigment
epithelium ( RPE ) , which performs at least seven vital functions , one of the most obvious being to supply oxygen and other necessary nutrients needed for the
photoreceptors to function . These nutrients include glucose , fatty acids , and retinal .
</item 7>

<item 8>
Retina
The neuropil layers are the outer plexiform layer and the inner plexiform layer . In the outer neuropil layer , the rods and cones connect to the vertically
running bipolar cells , and the horizontally oriented horizontal cells connect to ganglion cells . The central retina predominantly contains cones , while the
peripheral retina predominantly contains rods . In total , there are about seven million cones and a hundred million rods . At the centre of the macula is the
foveal pit where the cones are narrow and long , and , arranged in a hexagonal mosaic , the most dense . At the foveal pit the other retinal layers are
displaced , before building up along the foveal slope until the rim of the fovea , or parafovea , is reached , which is the thickest portion of the retina . The
macula has a yellow pigmentation , from screening pigments , and is known as the macula lutea . The area directly surrounding the fovea has the highest density
of rods converging on single bipolar cells . Since its cones have a much lesser convergence of signals , the fovea allows for the sharpest vision the eye can
attain .
</item 8>

<item 9>
Retina
The layers and anatomical correlation are as follows : OCT scan of the macular area of a retina at 800 nm , axial resolution 3 μm From innermost to outermost ,
the layers identifiable by OCT are as follows : # OCT Layer / Conventional Label Anatomical Correlate Reflectivity on OCT Specific anatomical boundaries ?
Additional references Posterior cortical vitreous Posterior cortical vitreous Hyper - reflective Yes Preretinal space In eyes where the vitreous has fully or
partially detached from the retina , this is the space created between the posterior cortical vitreous face and the internal limiting membrane of the retina .
Hypo - reflective Internal limiting membrane ( ILM ) Formed by Müller cell endfeet ( unclear if it can be observed on OCT ) Hyper - reflective No Nerve fiber
layer ( NFL ) Ganglion cell axons travelling towards the optic nerve Ganglion cell layer ( GCL ) Ganglion cell bodies ( and some displaced amacrine cells ) Hypo
- reflective 5 Inner plexiform layer ( IPL ) Synapses between bipolar , amacrine and ganglion cells Hyper - reflective 6 Inner nuclear layer ( INL ) a )
Horizontal ,
</item 9>

<item 10>
Retina
In birds ( edit ) The bird retina is devoid of blood vessels , perhaps to give unobscured passage of light for forming images , thus giving better resolution .
It is , therefore , a considered view that the bird retina depends for nutrition and oxygen supply on a specialized organ , called the `` pecten '' or pecten
oculi , located on the blind spot or optic disk . This organ is extremely rich in blood vessels and is thought to supply nutrition and oxygen to the bird retina
by diffusion through the vitreous body . The pecten is highly rich in alkaline phosphatase activity and polarized cells in its bridge portion -- both befitting
its secretory role . Pecten cells are packed with dark melanin granules , which have been theorized to keep this organ warm with the absorption of stray light
falling on the pecten . This is considered to enhance metabolic rate of the pecten , thereby exporting more nutritive molecules to meet the stringent energy
requirements of the retina during long periods of exposure to light .
</item 10>

<item 11>
Retina
( Based on a drawing by Ramón y Cajal , 1911 . ) Illustration of the distribution of cone cells in the fovea of an individual with normal color vision ( left )
, and a color blind ( protanopic ) retina . Note that the center of the fovea holds very few blue - sensitive cones . Distribution of rods and cones along a
line passing through the fovea and the blind spot of a human eye The vertebrate retina has ten distinct layers . From closest to farthest from the vitreous body
: Inner limiting membrane -- basement membrane elaborated by Müller cells . Nerve fibre layer -- axons of the ganglion cell nuclei ( note that a thin layer of
Müller cell footplates exists between this layer and the inner limiting membrane ) . Ganglion cell layer -- contains nuclei of ganglion cells , the axons of
which become the optic nerve fibres for messages and some displaced amacrine cells . Inner plexiform layer -- contains the synapse between the bipolar cell
axons and the dendrites of the ganglion and amacrine cells .
</item 11>

<item 12>
Evolution of the eye
In both vertebrates and octopodes , 1 represents the retina , 2 represents the nerve fibers , and 3 represents the optic nerve . Main article : Evolutionary
baggage The eyes of many animals record their evolutionary history in their contemporary anatomy . The vertebrate eye , for instance , is built `` backwards and
upside down '' , requiring `` photons of light to travel through the cornea , lens , aqueous fluid , blood vessels , ganglion cells , amacrine cells ,
horizontal cells , and bipolar cells before they reach the light - sensitive rods and cones that transduce the light signal into neural impulses , which are
then sent to the visual cortex at the back of the brain for processing into meaningful patterns . '' While such a construct has some drawbacks , it also allows
the outer retina of the vertebrates to sustain higher metabolic activities as compared to the non-inverted design . It also allowed for the evolution of the
choroid layer , including the retinal pigment epithelial ( RPE ) cells , which play an important role in protecting the photoreceptive cells from photo -
oxidative damage .
</item 12>

<item 13>
Uvea
Pharmacological control over pupil size remains an important part of the treatment of some ocular diseases . Drugs can also reduce the metabolically active
process of secreting aqueous humour , which is important in treating both acute and chronic glaucoma . Immunology ( edit ) The normal uvea consists of immune
competent cells , particularly lymphocytes , and is prone to respond to inflammation by developing lymphocytic infiltrates . A rare disease called sympathetic
ophthalmia may represent ' cross-reaction ' between the uveal and retinal antigens ( i.e. , the body 's inability to distinguish between them , with resulting
misdirected inflammatory reactions ) . Clinical significance ( edit ) See uveitis , choroiditis , iritis , iridocyclitis , anterior uveitis , sympathetic
ophthalmia , and uveal melanoma . References ( edit ) Jump up ^ https://en.oxforddictionaries.com/definition/uvea Jump up ^ eye , human. `` Encyclopædia
Britannica from Encyclopædia Britannica 2006 Ultimate Reference Suite DVD 2009 External links ( edit ) MedlinePlus Encyclopedia 002337 Diagram at visionweb.
</item 13>

<item 14>
Uvea
com ( hide ) Anatomy of the globe of the human eye Fibrous tunic ( outer ) Sclera Episcleral layer Schlemm 's canal Trabecular meshwork Cornea Limbus layers
Epithelium Bowman 's Stroma Dua 's layer Descemet 's Endothelium Uvea / vascular tunic ( middle ) Choroid Capillary lamina of choroid Bruch 's membrane Sattler
's layer Ciliary body Ciliary processes Ciliary muscle Pars plicata Pars plana Iris Stroma Pupil Iris dilator muscle Iris sphincter muscle Retina ( inner )
Layers Inner limiting membrane Nerve fiber layer Ganglion cell layer Inner plexiform layer Inner nuclear layer Outer plexiform layer Outer nuclear layer
External limiting membrane Layer of rods and cones Retinal pigment epithelium Cells Photoreceptor cells ( Cone cell , Rod cell ) → ( Horizontal cell ) → Bipolar
cell → ( Amacrine cell ) → Retina ganglion cell ( Midget cell , Parasol cell , Bistratified cell , Giant retina ganglion cells , Photosensitive ganglion cell )
→ Diencephalon : P cell , M cell , K cell ,
</item 14>

<item 15>
Retina
Function , and Evolution '' Retina -- Cell Centered Database Histology image : 07901loa -- Histology Learning System at Boston University MedlinePlus
Encyclopedia 002291 ( hide ) Anatomy of the globe of the human eye Fibrous tunic ( outer ) Sclera Episcleral layer Schlemm 's canal Trabecular meshwork Cornea
Limbus layers Epithelium Bowman 's Stroma Dua 's layer Descemet 's Endothelium Uvea / vascular tunic ( middle ) Choroid Capillary lamina of choroid Bruch 's
membrane Sattler 's layer Ciliary body Ciliary processes Ciliary muscle Pars plicata Pars plana Iris Stroma Pupil Iris dilator muscle Iris sphincter muscle
Retina ( inner ) Layers Inner limiting membrane Nerve fiber layer Ganglion cell layer Inner plexiform layer Inner nuclear layer Outer plexiform layer Outer
nuclear layer External limiting membrane Layer of rods and cones Retinal pigment epithelium Cells Photoreceptor cells ( Cone cell , Rod cell ) → ( Horizontal
cell ) → Bipolar cell → ( Amacrine cell ) → Retina ganglion cell ( Midget cell , Parasol cell ,
</item 15>

<item 16>
Retina
In section , the retina is no more than 0.5 mm thick . It has three layers of nerve cells and two of synapses , including the unique ribbon synapse . The optic
nerve carries the ganglion cell axons to the brain , and the blood vessels that supply the retina . The ganglion cells lie innermost in the eye while the
photoreceptive cells lie beyond . Because of this counter-intuitive arrangement , light must first pass through and around the ganglion cells and through the
thickness of the retina , ( including its capillary vessels , not shown ) before reaching the rods and cones . Light is absorbed by the retinal pigment
epithelium or the choroid ( both of which are opaque ) . The white blood cells in the capillaries in front of the photoreceptors can be perceived as tiny bright
moving dots when looking into blue light . This is known as the blue field entoptic phenomenon ( or Scheerer 's phenomenon ) . Between the ganglion cell layer
and the rods and cones there are two layers of neuropils where synaptic contacts are made . The neuropil layers are the outer plexiform layer and the inner
plexiform layer .
</item 16>

<item 17>
Uvea
Uvea - wikipedia Uvea Jump to : navigation , search For the Pacific island and chiefdom in Wallis and Futuna , see Wallis ( island ) and Uvea ( Wallis and
Futuna ) . For the Pacific commune and island in New Caledonia , see Ouvéa and Ouvéa Island . This article needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( February 2014 ) ( Learn how and when to
remove this template message ) Uvea Horizontal section of the eyeball . The constituents of the uvea follow : iris labeled at top , ciliary body labeled at
upper right , and choroid labeled at center right . ) Details Identifiers Latin tunica vasculosa bulbi MeSH D014602 TA A15. 2.03. 001 FMA 58103 Anatomical
terminology ( edit on Wikidata ) The uvea ( / ˈjuːvɪə / ) ( Lat .
</item 17>

<item 18>
Retina
The D-V axis is established by a ventral to dorsal gradient of VAX2 , whereas the N-T axis is coordinated by expression of the forkhead transcription factors
FOXD1 and FOXG1 . Additional gradients are formed within the retina that aid in proper targeting of RGC axons that function to establish the retinotopic map .
Blood supply ( edit ) hide This article has multiple issues . Please help improve it or discuss these issues on the talk page . ( Learn how and when to remove
these template messages ) This section needs expansion . You can help by adding to it . ( October 2016 ) This section may contain improper references to self -
published sources . Please help improve it by removing references to unreliable sources , where they are used inappropriately . ( October 2016 ) ( Learn how and
when to remove this template message ) ( Learn how and when to remove this template message ) Fundus photograph showing the blood vessels in a normal human
retina . Veins are darker and slightly wider than corresponding arteries . The optic disc is at right , and the macula lutea is near the centre .
</item 18>

<item 19>
Retina
The optics of the eye create a focused two - dimentional image of the visual world on the retina , which translates that image into electrical neural impulses
to the brain to create visual perception , the retina serving much the same function as film or a CCD in a camera . The retina consists of several layers of
neurons interconnected by synapses . The neural retina refers to the three layers of neural cells ( photo receptor cells , bipolar cells , and ganglion cells )
within the retina , which in its entirety comprises ten distinct layers , including an outer layer of pigmented epithelial cells . The only neural cells that
are directly sensitive to light are the photoreceptor cells , which are of two types : rods and cones . Rods function mainly in dim light and provide black -
and - white vision while cones are responsible for the perception of colour . A third type of photoreceptor , the photosensitive ganglion cells , is important
for entrainment and reflexive responses to the brightness of light . Light striking the retina initiates a cascade of chemical and electrical events that
ultimately trigger nerve impulses that are sent to various visual centres of the brain through the fibres of the optic nerve .
</item 19>

<item 20>
Uvea
M cell , K cell , Muller glia Other Macula Perifoveal area Parafoveal area Fovea Foveal avascular zone Foveola Optic disc Optic cup Ora serrata Anatomical
regions of the eye Anterior segment Adnexa Fibrous tunic Anterior chamber Aqueous humour Iris Posterior chamber Ciliary body Lens Capsule of lens Zonule of Zinn
Posterior segment Vitreous chamber Vitreous body Retina Choroid Other Keratocytes Ocular immune system Optical coherence tomography Eye care professional Eye
disease Refractive error Accommodation Physiological Optics Visual perception Retrieved from `` https://en.wikipedia.org/w/index.
</item 20>
=== END ITEM id=a402389b313e816e ===
