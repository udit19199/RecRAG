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

=== ITEM id=cf0ce71b5824a126 ===
Gold sentences and facts:
Sentence 0: Newgate School is a post-secondary non-profit vocational-technical school for residents of Minneapolis and Saint Paul, Minnesota and the surrounding area. Newgate provides tuition-free automotive vocational training and technical career placement opportunities for low income adults. It offers professional automotive technical certification in three areas: Auto-body Repair, Auto mechanics and Detailing. Graduates are qualified to work as career apprentices in the auto services industry. Newgate’s practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings or for whom English is a second language. In 1981, Newgate pioneered the concept of using the sales of car donations as the single funding source for the school, thereby eliminating the dependence on tax-based government funding for support. Newgate began its Wheels for Women Program in 1996. Donated cars are repaired by the students and provided at no cost to single moms referred by social service agencies like the Jeremiah Program or Lutheran Social Services. Newgate provides approximately 50 cars per year through the Wheels program. In 2004, with bonds financed by the City of Minneapolis, the school constructed a new modern training facility and expanded its Auto Mechanics Training program.
  Fact 0.0: Newgate School is a post-secondary non-profit vocational-technical school for residents of Minneapolis and Saint Paul, Minnesota and the surrounding area.
  Fact 0.1: Newgate provides tuition-free automotive vocational training for low income adults.
  Fact 0.2: Newgate provides technical career placement opportunities for low income adults.
  Fact 0.3: Newgate offers professional automotive technical certification in three areas: Auto-body Repair, Auto mechanics and Detailing.
  Fact 0.4: Graduates of Newgate are qualified to work as career apprentices in the auto services industry.
  Fact 0.5: Newgate's practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings.
  Fact 0.6: Newgate's practical, hands-on approach to teaching technical skills is highly successful with students for whom English is a second language.
  Fact 0.7: In 1981, Newgate pioneered the concept of using the sales of car donations as the single funding source for the school.
  Fact 0.8: Newgate's use of car donation sales eliminated the school's dependence on tax-based government funding for support.
  Fact 0.9: Newgate began its Wheels for Women Program in 1996.
  Fact 0.10: Donated cars are repaired by Newgate students and provided at no cost to single moms referred by social service agencies like the Jeremiah Program or Lutheran Social Services.
  Fact 0.11: Newgate provides approximately 50 cars per year through the Wheels program.
  Fact 0.12: In 2004, with bonds financed by the City of Minneapolis, Newgate constructed a new modern training facility.
  Fact 0.13: In 2004, Newgate expanded its Auto Mechanics Training program.
Sentence 1: The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the Mississippi River at the city of Cairo, Illinois.
  Fact 1.0: The river follows a roughly southwest and then west-northwest course until Cincinnati.
  Fact 1.1: The river then bends to a west-southwest course for most of its length.
  Fact 1.2: The river's course forms the northern borders of West Virginia and Kentucky.
  Fact 1.3: The river's course forms the southern borders of Ohio, Indiana and Illinois.
  Fact 1.4: The river joins the Mississippi River at the city of Cairo, Illinois.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the river's confluence with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 2.3: Minneapolis has 13 lakes.
  Fact 2.4: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.5: Many of Minneapolis's waters are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 2.6: Minneapolis was once the world's flour milling capital.
  Fact 2.7: Minneapolis was a hub for timber.
  Fact 2.8: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 2.9: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.10: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.11: Minneapolis is an integral link to the global economy.
  Fact 2.12: Minneapolis is categorized as a global city.
Sentence 3: Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England Book Awards in 1997.
  Fact 3.0: Berg was born in Saint Paul, Minnesota, USA.
  Fact 3.1: Berg lived in Boston prior to her residence in Chicago.
  Fact 3.2: Berg studied English at the University of Minnesota.
  Fact 3.3: Berg later ended up with a nursing degree.
  Fact 3.4: Berg's writing career started when she won an essay contest in 'Parents' magazine.
  Fact 3.5: Berg's novels have sold in large numbers since her debut novel in 1993.
  Fact 3.6: Berg's novels have received several awards and nominations since her debut novel in 1993.
  Fact 3.7: Some critics have tagged Berg's novels as sentimental.
  Fact 3.8: Berg won the New England Book Awards in 1997.

Retrieved items:
<item 1>
Hocking River
The Hocking River (formerly the Hockhocking River) is a right tributary of the Ohio River in southeastern Ohio in the United States.
</item 1>

<item 2>
Carroll Lee Cropper Bridge
The Carroll Lee Cropper Bridge is a continuous steel arch-shaped truss bridge over the Ohio River between Indiana and Kentucky. Built in 1977, the four-lane
arched truss span provides a western Ohio River crossing for the Interstate 275 beltway around the Cincinnati area. The section of Interstate 275 on the Cropper
bridge is the only Interstate highway in the Cincinnati, Ohio area that goes between Indiana and Kentucky. The bridge is the only highway bridge crossing for
west of the Cincinnati downtown area. The Markland Locks and Dam, which carries Indiana State Road 101 and Kentucky Route 1039, is south and west of the Cropper
Bridge.
</item 2>

<item 3>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 3>

<item 4>
Cincinnati Southern Bridge
The Cincinnati Southern Bridge, officially the Cincinnati Southern Railroad Swinging Truss Bridge, is a swing bridge that carries the Norfolk Southern Railway
over the Ohio River between Cincinnati, Ohio and Ludlow, Kentucky in the United States. The bridge is composed of four through truss spans: a main span on the
northern side of the bridge, a currently unused swing span on the southern side, and two additional spans over the main shipping channels in the center of the
bridge. The bridge crosses the Ohio River just downstream from downtown Cincinnati, and can be seen clearly from the lower level of the nearby Brent Spence
Bridge.
</item 4>

<item 5>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 5>

<item 6>
Philadelphia
Historically, Philadelphia sourced its water by the Fairmount Water Works, the nation's first major urban water supply system. In 1909, Water Works was
decommissioned as the city transitioned to modern sand filtration methods. Today, the Philadelphia Water Department (PWD) provides drinking water, wastewater
collection, and stormwater services for Philadelphia, as well as surrounding counties. PWD draws about 57 percent of its drinking water from the Delaware River
and the balance from the Schuylkill River. The public wastewater system consists of three water pollution control plants, 21 pumping stations, and about 3,657
miles of sewers. A 2007 investigation by the Environmental Protection Agency found elevated levels of Iodine-131 in the city's potable water.[citation needed]
In 2012, the EPA's readings discovered that the city had the highest readings of I-131 in the nation. The city campaigned against an Associated Press report
that the high levels of I-131 were the results of local gas drilling in the Upper Delaware River.[citation needed]
</item 6>

<item 7>
Allegheny River
The Allegheny River (/ ˌæləˈɡeɪni / AL - ə - GAY - nee) is a principal tributary of the Ohio River; it is located in the Eastern United States. The Allegheny
River joins with the Monongahela River to form the Ohio River at the ``Point ''of Point State Park in Downtown Pittsburgh, Pennsylvania. The Allegheny River is,
by volume, the main headstream of the Ohio River.
</item 7>

<item 8>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 8>

<item 9>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 9>

<item 10>
Jennings Randolph Bridge
The Jennings Randolph Bridge, built in 1977, is the largest Pratt truss bridge in North America. It spans over the Ohio River between Chester, West Virginia and
East Liverpool, Ohio. The bridge is located on U.S. Route 30 and is named after U.S. Senator Jennings Randolph (D-WV). It replaced the 1897 Chester Bridge.
</item 10>
=== END ITEM id=cf0ce71b5824a126 ===

=== ITEM id=96f6272911a17c50 ===
Gold sentences and facts:
Sentence 0: Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus recorded in 1959 and released on the United Artists label. The original release was titled Jazz Portraits and a subsequent edition titled Wonderland.
  Fact 0.0: Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus.
  Fact 0.1: Jazz Portraits: Mingus in Wonderland was recorded in 1959.
  Fact 0.2: Jazz Portraits: Mingus in Wonderland was released on the United Artists label.
  Fact 0.3: The original release was titled Jazz Portraits.
  Fact 0.4: A subsequent edition was titled Wonderland.
Sentence 1: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 1.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 1.1: The revived race was held on Saturday night under the lights.
  Fact 1.2: Phoenix is long considered a popular Indy car track.
  Fact 1.3: Phoenix has a rich history of open wheel races.
  Fact 1.4: Phoenix's history includes a spectacular crash involving Johnny Rutherford in 1980.
  Fact 1.5: Phoenix's history includes the final career victory for Indy legend Mario Andretti in 1993.
Sentence 2: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 2.0: Charles Mingus was born in Nogales, Arizona.
  Fact 2.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 2.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 2.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 2.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 2.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 2.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 2.7: Charles Mingus's ancestors included German American, African American, and Native American people.
Sentence 3: Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the 50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
  Fact 3.0: Arizona is a state in the southwestern region of the United States.
  Fact 3.1: Arizona's Navajo name is Hoozdo Hahoodzo.
  Fact 3.2: Arizona's O'odham name is Alĭ ṣonak.
  Fact 3.3: Arizona is also part of the Western and the Mountain states.
  Fact 3.4: Arizona is the sixth largest of the 50 states.
  Fact 3.5: Arizona is the 14th most populous of the 50 states.
  Fact 3.6: Arizona's capital and largest city is Phoenix.
  Fact 3.7: Arizona shares the Four Corners region with Utah, Colorado, and New Mexico.
  Fact 3.8: Arizona's other neighboring states are Nevada and California, to the west.
  Fact 3.9: Arizona's other neighboring Mexican states are Sonora and Baja California, to the south and southwest.

Retrieved items:
<item 1>
Tijuana Moods
Tijuana Moods is an album by Charles Mingus originally recorded in 1957 but not released until June 1962. It was reissued in 1986 on CD as "New Tijuana Moods"
with four alternate takes. 2-CD expanded versions with further alternate takes were issued by RCA in 2000 and by Columbia in 2010.
</item 1>

<item 2>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 2>

<item 3>
The Black Saint and the Sinner Lady
The Black Saint and the Sinner Lady is a studio album by American jazz musician Charles Mingus, released on Impulse! Records in 1963. The album consists of a
single continuous composition—partially written as a ballet—divided into four tracks and six movements.
</item 3>

<item 4>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 4>

<item 5>
Oh Yeah (Charles Mingus album)
Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on
three of the cuts and playing piano throughout.
</item 5>

<item 6>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 6>

<item 7>
Van Cleve Opera House
The Van Cleve Opera House was an opera house located in Hartford City, Indiana in the United States. It opened in 1882. As of 1884 it was claimed to be able to
seat 700 people, but in 1902 it was seating 450 patrons. The opera house featured minstrel works, including around 1902, when "Mr. Mikado" by Frank Dumont was
performed. The opera house also hosted academic lectures.
</item 7>

<item 8>
Mingus Three
Mingus Three (also referred to as Trio) is an album by American bassist, composer and bandleader Charles Mingus with pianist Hampton Hawes and drummer Dannie
Richmond which was recorded in 1957 and first released on the Jubilee label.
</item 8>

<item 9>
George Adams (musician)
George Rufus Adams (April 29, 1940 Covington, Georgia – November 14, 1992 New York City) was an American jazz musician who played tenor saxophone, flute and
bass clarinet. He is best known for his work with Charles Mingus, Gil Evans, Roy Haynes and in the quartet he co-led with pianist Don Pullen, featuring bassist
Cameron Brown and drummer Dannie Richmond. He was also known for his idiosyncratic singing.
</item 9>

<item 10>
Something Like a Bird
Something Like a Bird is an album by Charles Mingus, released on the Atlantic label in 1981. The album reached a peak position of number 37 on the "Billboard"
Jazz Albums chart. Mingus is featured as composer and director but does not actually play on this album as his ALS had progressed to the point where he was no
longer able to do so. These were the last sessions of his own music he ever participated in, although he did attend one session for the partial collaboration
with Joni Mitchell, Mingus before his death in January 1979.
</item 10>

<item 11>
Tijuana Jazz
Tijuana Jazz is an album by American jazz vibraphonist Gary McFarland and trumpeter Clark Terry featuring performances recorded in 1965 for the Impulse! label.
The album was also released in the UK on the HMV label as CLP3541.
</item 11>

<item 12>
Mingus Plays Piano
Mingus Plays Piano is a 1963 solo jazz album by Charles Mingus. The album is notable for Mingus's departure from his usual role as composer and double-bassist
in ensemble recordings, instead playing piano without any additional musicians.
</item 12>

<item 13>
The Jazz Experiments of Charlie Mingus
The Jazz Experiments of Charlie Mingus is an album by jazz bassist and composer Charles Mingus released on the Bethlehem label. The album is a compilation of
tracks originally released by Period Records as two 10-inch LP's entitled Jazzical Moods and co-credited to John LaPorta.
</item 13>

<item 14>
A Modern Jazz Symposium of Music and Poetry
A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in
the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's
Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the
basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
</item 14>

<item 15>
East Coasting
East Coasting is an album by Charles Mingus, recorded and released in 1957. It was reissued on CD with bonus takes in 1993.
</item 15>

<item 16>
Changes Two
Changes Two is an album by Charles Mingus. It was recorded on 27, 28, and 30 December 1974 at Atlantic Studios in New York City—the same sessions which resulted
in Mingus' album "Changes One". Accordingly, Atlantic Records initially released the record. In 1993, it was issued on CD by Rhino Records.
</item 16>

<item 17>
Charles Mingus
Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los
Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United
States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German
American, African American, and Native American.
</item 17>

<item 18>
Jazz Portraits: Mingus in Wonderland
Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus recorded in 1959 and released on the United Artists label. The
original release was titled Jazz Portraits and a subsequent edition titled Wonderland.
</item 18>

<item 19>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 19>

<item 20>
The Jazz Skyline
The Jazz Skyline is an album by American jazz vibraphonist Milt Jackson featuring performances recorded in 1956 and released on the Savoy label.
</item 20>
=== END ITEM id=96f6272911a17c50 ===

=== ITEM id=ee285c9b4d4e9b46 ===
Gold sentences and facts:
Sentence 0: The film stars Rosalind Russell, Jack Hawkins, Richard Beymer, Maximilian Schell, and Annette Gorman, with an early screen appearance from Lana Wood, the sister of Natalie Wood.
  Fact 0.0: The film stars Rosalind Russell.
  Fact 0.1: The film stars Jack Hawkins.
  Fact 0.2: The film stars Richard Beymer.
  Fact 0.3: The film stars Maximilian Schell.
  Fact 0.4: The film stars Annette Gorman.
  Fact 0.5: The film has an early screen appearance from Lana Wood.
  Fact 0.6: Lana Wood is the sister of Natalie Wood.
Sentence 1: Maureen O'Hara as Doris Walker John Payne as Frederick M. ``Fred ''Gailey Edmund Gwenn as Kris Kringle Gene Lockhart as The Hon. Henry X. Harper Natalie Wood as Susan Walker Porter Hall as Granville Sawyer William Frawley as Charlie Halloran Jerome Cowan as District Attorney Thomas Mara Philip Tonge as Julian Shellhammer
  Fact 1.0: Maureen O'Hara plays Doris Walker.
  Fact 1.1: John Payne plays Frederick M. "Fred" Gailey.
  Fact 1.2: Edmund Gwenn plays Kris Kringle.
  Fact 1.3: Gene Lockhart plays The Hon. Henry X. Harper.
  Fact 1.4: Natalie Wood plays Susan Walker.
  Fact 1.5: Porter Hall plays Granville Sawyer.
  Fact 1.6: William Frawley plays Charlie Halloran.
  Fact 1.7: Jerome Cowan plays District Attorney Thomas Mara.
  Fact 1.8: Philip Tonge plays Julian Shellhammer.

Retrieved items:
<item 1>
Miracle on 34th Street
Attorney Fred Gailey (John Payne), Doris's neighbor, takes the young divorcée's daughter Susan (Natalie Wood) to see Santa. Doris has raised her to not believe
in fairy tales, but Susan is shaken after seeing Kris speak Dutch with a girl who does not know English. Doris asks Kringle to tell Susan that he is not Santa,
but he insists that he is.
</item 1>

<item 2>
Miracle on 34th Street
Jack Albertson as Post Office Mail Sorter Harry Antrim as R.H. Macy Lela Bliss as Mrs. Shellhammer Jeff Corey as Reporter Mary Field as Dutch Girl's Adopted
Mother William Forrest as Dr. Rogers at Bellevue Alvin Greenman as Alfred Theresa Harris as Cleo, the Walkers' maid / housekeeper Percy Helton as Drunken Santa
Claus Herbert Heyes as Mr. Gimbel Robert Karnes as 2nd Bellevue Intern Snub Pollard as Mail - Bearing Court Officer Thelma Ritter as Peter's Mother James Seay
as Dr. Pierce, physician at the Brooks Memorial Home for the Aged
</item 2>

<item 3>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 3>

<item 4>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 4>

<item 5>
Miracle on 34th Street
Miracle on 34th Street Theatrical release poster Directed by George Seaton Produced by William Perlberg Screenplay by George Seaton Story by Valentine Davies
Starring Maureen O'Hara John Payne Natalie Wood Edmund Gwenn Music by Cyril J. Mockridge Cinematography Lloyd Ahern Charles G. Clarke Edited by Robert L.
Simpson Production company 20th Century Fox Distributed by 20th Century Fox Release date June 4, 1947 (1947 - 06 - 04) Running time 96 minutes Country United
States Language English Budget $630,000 Box office $2.7 million (US rentals)
</item 5>

<item 6>
Miracle on 34th Street
Maureen O'Hara as Doris Walker John Payne as Frederick M. ``Fred ''Gailey Edmund Gwenn as Kris Kringle Gene Lockhart as The Hon. Henry X. Harper Natalie Wood as
Susan Walker Porter Hall as Granville Sawyer William Frawley as Charlie Halloran Jerome Cowan as District Attorney Thomas Mara Philip Tonge as Julian
Shellhammer
</item 6>

<item 7>
Mara Wilson
Mara Elizabeth Wilson (born July 24, 1987) is an American writer and former child actress. She is known for playing Natalie Hillard in Mrs. Doubtfire (1993),
Susan Walker in Miracle on 34th Street (1994), Matilda Wormwood in Matilda (1996) and Lily Stone in Thomas and the Magic Railroad (2000). Since retiring from
film acting, Wilson has focused on writing.
</item 7>

<item 8>
The Miracle Child
The Miracle Child (French: L'enfant du miracle) is a 1932 French science fiction film based on a play of the same name by Robert Charvay and Paul Gavault. The
plot of the film centers around a widow named Blanche Montel who endeavours to find a man with whom to produce a child so that she can pretend that the child
was her late husband's and so inherit a fortune. In a scene which has been cited as particularly humorous, a few characters interrupt a Spiritualist séance and
are subsequently believed to be ghosts. Ginette Leclerc's minor role in "The Miracle Child" was one of her first acting roles in a long and successful career.
</item 8>

<item 9>
Miracle on 34th Street
Miracle on 34th Street (originally released in the United Kingdom as The Big Heart) is a 1947 American Christmas comedy - drama film written and directed by
George Seaton and based on a story by Valentine Davies. It stars Maureen O'Hara, John Payne, Natalie Wood and Edmund Gwenn. The story takes place between
Thanksgiving Day and Christmas Day in New York City, and focuses on the impact of a department store Santa Claus who claims to be the real Santa. The film has
become a perennial Christmas favorite.
</item 9>

<item 10>
Miracle on 34th Street
Kris Kringle (Edmund Gwenn) is indignant to find that the man assigned to play Santa in the annual Macy's Thanksgiving Day Parade (Percy Helton) is intoxicated.
When he complains to event director Doris Walker (Maureen O'Hara), she persuades Kris to take his place. He does so well, he is hired to play Santa at Macy's
flagship New York City store on 34th Street.
</item 10>
=== END ITEM id=ee285c9b4d4e9b46 ===

=== ITEM id=415d33a8144cf6af ===
Gold sentences and facts:
Sentence 0: The Executive Board is responsible for the implementation of monetary policy (defined by the Governing Council) and the day-to-day running of the bank. It can issue decisions to national central banks and may also exercise powers delegated to it by the Governing Council. It is composed of the President of the Bank (currently Mario Draghi), the Vice-President (currently Vitor Constâncio) and four other members. They are all appointed for non-renewable terms of eight years. They are appointed "from among persons of recognised standing and professional experience in monetary or banking matters by common accord of the governments of the Member States at the level of Heads of State or Government, on a recommendation from the Council, after it has consulted the European Parliament and the Governing Council of the ECB". The Executive Board normally meets every Tuesday.
  Fact 0.0: The Executive Board is responsible for the implementation of monetary policy, as defined by the Governing Council.
  Fact 0.1: The Executive Board is responsible for the day-to-day running of the bank.
  Fact 0.2: The Executive Board can issue decisions to national central banks.
  Fact 0.3: The Executive Board may exercise powers delegated to it by the Governing Council.
  Fact 0.4: The Executive Board is composed of the President of the Bank (currently Mario Draghi).
  Fact 0.5: The Executive Board is composed of the Vice-President (currently Vitor Constâncio).
  Fact 0.6: The Executive Board is composed of four other members.
  Fact 0.7: All Executive Board members are appointed for non-renewable terms of eight years.
  Fact 0.8: Executive Board members are appointed from among persons of recognised standing and professional experience in monetary or banking matters.
  Fact 0.9: Executive Board members are appointed by common accord of the governments of the Member States at the level of Heads of State or Government.
  Fact 0.10: Executive Board members are appointed on a recommendation from the Council, after it has consulted the European Parliament and the Governing Council of the ECB.
  Fact 0.11: The Executive Board normally meets every Tuesday.
Sentence 1: The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction of the new headquarters.
  Fact 1.0: The European Central Bank (ECB) is the central bank for the euro.
  Fact 1.1: The ECB administers monetary policy of the eurozone.
  Fact 1.2: The eurozone consists of 19 EU member states.
  Fact 1.3: The eurozone is one of the largest currency areas in the world.
  Fact 1.4: The ECB is one of the world's most important central banks.
  Fact 1.5: The ECB is one of the seven institutions of the European Union listed in the Treaty on European Union (TEU).
  Fact 1.6: The capital stock of the ECB is owned by the central banks of all 28 EU member states.
  Fact 1.7: The Treaty of Amsterdam established the ECB in 1998.
  Fact 1.8: The ECB is headquartered in Frankfurt, Germany.
  Fact 1.9: As of 2015, the President of the ECB is Mario Draghi.
  Fact 1.10: Mario Draghi is former governor of the Bank of Italy.
  Fact 1.11: Mario Draghi is former member of the World Bank.
  Fact 1.12: Mario Draghi is former managing director of the Goldman Sachs international division (2002-2005).
  Fact 1.13: The ECB primarily occupied the Eurotower prior to, and during, the construction of the new headquarters.

Retrieved items:
<item 1>
European Central Bank
Although the ECB is governed by European law directly and thus not by corporate law applying to private law companies, its set-up resembles that of a
corporation in the sense that the ECB has shareholders and stock capital. Its capital is five billion euros which is held by the national central banks of the
member states as shareholders. The initial capital allocation key was determined in 1998 on the basis of the states' population and GDP, but the key is
adjustable. Shares in the ECB are not transferable and cannot be used as collateral.
</item 1>

<item 2>
President of the European Parliament
President of the European Parliament Logo of the Parliament Flag of the EU Incumbent Antonio Tajani since 17 January 2017 European Parliament Institutions of
the European Union Style Mr. President (When addressed in the Parliament) Status Presiding officer Member of European Parliament Residence Louise Weiss building
Seat Strasbourg, France Appointer European Parliament Term length Two years and six months, renewable once Inaugural holder Paul Henri Spaak / Robert Schuman
Formation 1952 / 1958 Deputy Vice President of the European Parliament Website europarl.europa.eu
</item 2>

<item 3>
2011 Latvian presidential election
Indirect presidential elections were held in Latvia on 2 June 2011. Incumbent president Valdis Zatlers was standing again, as well as Andris Bērziņš (Saeima
member for the Union of Greens and Farmers), a former head of SEB Unibanka (not to be confused with Andris Bērziņš, former PM from Latvia's First Party/Latvian
Way); Bērziņš was nominated by five Saeima members of the Union of Greens and Farmers just two days before the nomination deadline, although the party was
assumed to back Zatlers for reelection.
</item 3>

<item 4>
Federal Reserve Board of Governors
The Board of Governors of the Federal Reserve System, commonly known as the Federal Reserve Board, is the main governing body of the Federal Reserve System. It
is charged with overseeing the Federal Reserve Banks and with helping implement monetary policy of the United States. Governors are appointed by the President
of the United States and confirmed by the Senate for staggered 14 - year terms.
</item 4>

<item 5>
European Union law
Although the European Union does not have a codified constitution, like every political body it has laws which "constitute" its basic governance structure. The
EU's primary constitutional sources are the Treaty on European Union (TEU) and the Treaty on the Functioning of the European Union (TFEU), which have been
agreed or adhered to among the governments of all 28 member states. The Treaties establish the EU's institutions, list their powers and responsibilities, and
explain the areas in which the EU can legislate with Directives or Regulations. The European Commission has the initiative to propose legislation. During the
ordinary legislative procedure, the Council (which are ministers from member state governments) and the European Parliament (elected by citizens) can make
amendments and must give their consent for laws to pass. The Commission oversees departments and various agencies that execute or enforce EU law. The "European
Council" (rather than the Council, made up of different government Ministers) is composed of the Prime Ministers or executive Presidents of the member states.
It appoints the Commissioners and the board of the European Central Bank.
</item 5>

<item 6>
European Central Bank
The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and
administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the
world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital
stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in
Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former
managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction
of the new headquarters.
</item 6>

<item 7>
Tanzania
United States President Barack Obama and key advisers introduced a series of regulatory proposals in June 2009. The proposals address consumer protection,
executive pay, bank financial cushions or capital requirements, expanded regulation of the shadow banking system and derivatives, and enhanced authority for the
Federal Reserve to safely wind-down systemically important institutions, among others. In January 2010, Obama proposed additional regulations limiting the
ability of banks to engage in proprietary trading. The proposals were dubbed "The Volcker Rule", in recognition of Paul Volcker, who has publicly argued for the
proposed changes.
</item 7>

<item 8>
Egidio Vagnozzi
Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church. He served as the second president of the Prefecture for
the Economic Affairs of the Holy See from 1968 until his death, and was elevated to the cardinalate in 1967.
</item 8>

<item 9>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
</item 9>

<item 10>
Christophe Béchu
Christophe Béchu (born 11 June 1974 in Angers, Maine-et-Loire) is a French politician, President of the General Council of the Maine-et-Loire department since
2004 and Member of the European Parliament (MEP) elected in the 2009 European election to 2011 for the West France constituency. A former member of DL, he was a
member of the leading centre-right Union for a Popular Movement, later The Republicans, until leaving the party in early December 2017.
</item 10>

<item 11>
Estonia
As a member of the European Union, Estonia is considered a high-income economy by the World Bank. The GDP (PPP) per capita of the country, a good indicator of
wealth, was in 2015 $28,781 according to the IMF, between that of Slovak Republic and Lithuania, but below that of other long-time EU members such as Italy or
Spain. The country is ranked 8th in the 2015 Index of Economic Freedom, and the 4th freest economy in Europe. Because of its rapid growth, Estonia has often
been described as a Baltic Tiger beside Lithuania and Latvia. Beginning 1 January 2011, Estonia adopted the euro and became the 17th eurozone member state.
</item 11>

<item 12>
Cyprus Popular Bank
She tendered her resignation due to disagreements, with the Governor of the Central Bank of Cyprus and the Central Bank Board members, who amended the lawyers
of the legacy entity, without consulting her. Veteran banker Chris Pavlou who is an expert in Treasury and risk management took over as Special Administrator of
the legacy entity in April 2015 until December 2016. The legacy entity is pursuing legal action against former major shareholder Marfin Investment Group.
</item 12>

<item 13>
Karl Schiller
Karl August Fritz Schiller (24 April 1911 – 26 December 1994) was a German economist and politician of the Social Democratic Party (SPD). From 1966 to 1972, he
was Federal Minister of Economic Affairs and from 1971 to 1972 Federal Minister of Finance. He was the inventor of the "magic square", depicting Economic
equilibrium, and of the "Concerted activity" ("") to reflate the German market. He is thus seen as one of the most influential German economists beside Ludwig
Erhard.
</item 13>

<item 14>
Save Italy
Save Italy is the name of the economic recovery plan Italian Prime Minister Mario Monti. The package of fiscal adjustments is worth €30 billion ($40 billion)
over three years, and includes tax increases, pension cuts, stronger protection against tax evasion, and an increase in the retirement age. The reform package
is meant to reduce debt, balance the budget and increase investor confidence.
</item 14>

<item 15>
Vladimir Urutchev
Vladimir Urutchev () (born 1 October 1954 in Smolyan Province) is a Bulgarian politician who serves as a Member of the European Parliament (MEP) for the GERB.
Following Bulgaria's accession to the European Union in 2007, he was elected as one of the first group of Bulgarian members of the European Parliament. He was
subsequently re-elected in 2009. Before becoming an MEP, Urutchev had worked as a nuclear engineer at the Kozloduy Nuclear Power Plant.
</item 15>

<item 16>
European Union law
While constitutional law concerns the European Union's governance structure, administrative law binds EU institutions and member states to follow the law. Both
member states and the Commission have a general legal right or "standing" (locus standi) to bring claims against EU institutions and other member states for
breach of the treaties. From the EU's foundation, the Court of Justice also held that the Treaties allowed citizens or corporations to bring claims against EU
and member state institutions for violation of the Treaties and Regulations, if they were properly interpreted as creating rights and obligations. However,
under Directives, citizens or corporations were said in 1986 to not be allowed to bring claims against other non-state parties. This meant courts of member
states were not bound to apply an EU law where a national rule conflicted, even though the member state government could be sued, if it would impose an
obligation on another citizen or corporation. These rules on "direct effect" limit the extent to which member state courts are bound to administer EU law. All
actions by EU institutions can be subject to judicial review, and judged by standards of proportionality, particularly where general principles of law, or
fundamental rights are engaged.
</item 16>

<item 17>
European Union law
It appoints the Commissioners and the board of the European Central Bank. The European Court of Justice is the supreme judicial body which interprets EU law,
and develops it through precedent. The Court can review the legality of the EU institutions' actions, in compliance with the Treaties. It can also decide upon
claims for breach of EU laws from member states and citizens.
</item 17>

<item 18>
Governor of the Bank of England
The 120th and current Governor is the Canadian Mark Carney, appointed in 2013. He is the first non-Briton to be appointed to the post, but made a commitment to
the Prime Minister to take up British citizenship.
</item 18>

<item 19>
History of economic thought
Milton Friedman (1912 -- 2006) of the Chicago School of Economics is one of the most influential economists of the late 20th, century, receiving the Nobel Prize
in Economics in 1976. He is known for A Monetary History of the United States (1963), in which he argued that the Great Depression was caused by the policies of
the Federal Reserve. Friedman argues that laissez - faire government policy is more desirable than government intervention in the economy. Governments should
aim for a neutral monetary policy oriented toward long - run economic growth, by gradual expansion of the money supply. He advocates the quantity theory of
money, that general prices are determined by money. Therefore, active monetary (e.g. easy credit) or fiscal (e.g. tax and spend) policy can have unintended
negative effects. In Capitalism and Freedom (1962), Friedman wrote:
</item 19>

<item 20>
European Union law
The remedy for a claimant where there has been a breach of the law is often monetary damages, but courts can also require specific performance or will grant an
injunction, in order to ensure the law is effective as possible.
</item 20>

<item 21>
European Central Bank
The Executive Board is responsible for the implementation of monetary policy (defined by the Governing Council) and the day-to-day running of the bank. It can
issue decisions to national central banks and may also exercise powers delegated to it by the Governing Council. It is composed of the President of the Bank
(currently Mario Draghi), the Vice-President (currently Vitor Constâncio) and four other members. They are all appointed for non-renewable terms of eight years.
They are appointed "from among persons of recognised standing and professional experience in monetary or banking matters by common accord of the governments of
the Member States at the level of Heads of State or Government, on a recommendation from the Council, after it has consulted the European Parliament and the
Governing Council of the ECB". The Executive Board normally meets every Tuesday.
</item 21>

<item 22>
Greece
According to the Constitution, executive power is exercised by the President of the Republic and the Government. From the Constitutional amendment of 1986 the
President's duties were curtailed to a significant extent, and they are now largely ceremonial; most political power thus lies in the hands of the Prime
Minister. The position of Prime Minister, Greece's head of government, belongs to the current leader of the political party that can obtain a vote of confidence
by the Parliament. The President of the Republic formally appoints the Prime Minister and, on his recommendation, appoints and dismisses the other members of
the Cabinet.
</item 22>

<item 23>
History of the euro
The euro came into existence on 1 January 1999, although it had been a goal of the European Union (EU) and its predecessors since the 1960s. After tough
negotiations, particularly due to opposition from the United Kingdom, the Maastricht Treaty entered into force in 1993 with the goal of creating an economic and
monetary union by 1999 for all EU states except the UK and Denmark (even though Denmark has a fixed exchange rate policy with the euro).
</item 23>

<item 24>
Bank of England
In 1998, it became an independent public organisation, wholly owned by the Treasury Solicitor on behalf of the government, with independence in setting monetary
policy.
</item 24>

<item 25>
Franck Proust
Franck Proust (born 2 May 1963, in Poitiers) is a French politician of the Union for a Popular Movement and member of the European Parliament since 2011, first
vice-chair of the French EPP Group delegation in the European Parliament. He is first deputy mayor of Nîmes. Being originally an entrepreneur, he is also an
insurance agent in Nîmes.
</item 25>

<item 26>
European Central Bank
The European Central Bank had stepped up the buying of member nations debt. In response to the crisis of 2010, some proposals have surfaced for a collective
European bond issue that would allow the central bank to purchase a European version of US Treasury bills. To make European sovereign debt assets more similar
to a US Treasury, a collective guarantee of the member states' solvency would be necessary.[b] But the German government has resisted this proposal, and other
analyses indicate that "the sickness of the euro" is due to the linkage between sovereign debt and failing national banking systems. If the European central
bank were to deal directly with failing banking systems sovereign debt would not look as leveraged relative to national income in the financially weaker member
states.
</item 26>

<item 27>
Nicolas Merindol
Nicolas Mérindol (born 1961 in Cambrai in the Nord Department, France), was the former CEO of the Groupe Caisse d’Épargne. Since July 2012 he has been the
Chairman and Partner of Amilton, a financial services group. He was formerly the Vice-Chairman for France of Banca Leonardo, a position he took up in January
2010. He has also served as the Chairman of Constructa Asset Management’s Board of Directors since December 2012.
</item 27>

<item 28>
Enlargement of the European Union
The EU's predecessor, the European Economic Community, was founded with the Inner Six member states in 1958, when the Treaty of Rome came into force. Since
then, the EU's membership has grown to twenty - eight, with the latest member state being Croatia, which joined in July 2013. The most recent territorial
enlargement of the EU was the incorporation of Mayotte in 2014. The most notable territorial reductions of the EU, and its predecessors, were the exit of
Algeria upon independence in 1962 and the exit of Greenland in 1985.
</item 28>

<item 29>
European Court of Auditors
It is frequently claimed that annual accounts have not been certified by the external auditor since 1994. In its annual report on the implementation of the 2009
EU Budget, the Court of Auditors found that the two biggest areas of the EU budget, agriculture and regional spending, have not been signed off on and remain
``materially affected by error ''.
</item 29>

<item 30>
Augusto Graziani
Augusto Graziani (4 May 1933 – 5 January 2014) was an Italian economist, Professor in Political Economy at University la Sapienza, most known for his
contribution to monetary economics in founding monetary circuit theory.
</item 30>

<item 31>
Primus inter pares
Various modern figures such as the Chair of the Federal Reserve, the prime minister of parliamentary regimes, the Federal President of Switzerland, the Chief
Justice of the United States, the Archbishop of Canterbury of the Anglican Communion and the Ecumenical Patriarch of the Eastern Orthodox Church fall under both
senses: bearing higher status and various additional powers while remaining still merely equal to their peers in important senses.
</item 31>

<item 32>
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 32>

<item 33>
Corina Crețu
Corina Crețu (born June 24, 1967 in Bucharest) is a Romanian politician and the incumbent European Commissioner for Regional Policy. Crețu is a member of the
Romanian PRO Romania and former Member of the European Parliament (sitting with the Progressive Alliance of Socialists and Democrats). Between June 2014 and
October 2014, she served as a Vice-President of the European Parliament.
</item 33>

<item 34>
Estonia
The Prime Minister has the right to appoint a maximum of three such ministers, as the limit of ministers in one government is fifteen. It is also known as the
cabinet. The cabinet carries out the country's domestic and foreign policy, shaped by parliament; it directs and co-ordinates the work of government
institutions and bears full responsibility for everything occurring within the authority of executive power. The government, headed by the Prime Minister, thus
represents the political leadership of the country and makes decisions in the name of the whole executive power.
</item 34>

<item 35>
European Union law
The European Commission is the main executive body of the European Union. Article 17(1) of the Treaty on European Union states the Commission should "promote
the general interest of the Union" while Article 17(3) adds that Commissioners should be "completely independent" and not "take instructions from any
Government". Under article 17(2), "Union legislative acts may only be adopted on the basis of a Commission proposal, except where the Treaties provide
otherwise." This means that the Commission has a monopoly on initiating the legislative procedure, although the Council is the "de facto catalyst of many
legislative initiatives". The Parliament can also formally request the Commission to submit a legislative proposal but the Commission can reject such a
suggestion, giving reasons. The Commission's President (currently an ex-Luxembourg Prime Minister, Jean-Claude Juncker) sets the agenda for the EU's work.
Decisions are taken by a simple majority vote, usually through a "written procedure" of circulating the proposals and adopting if there are no objections.
</item 35>

<item 36>
European Central Bank
However, if the debt rescheduling causes losses on loans held by European banks, it weakens the private banking system, which then puts pressure on the central
bank to come to the aid of those banks. Private-sector bond holders are an integral part of the public and private banking system. Another possible response is
for wealthy member countries to guarantee or purchase the debt of countries that have defaulted or are likely to default. This alternative requires that the tax
revenues and credit of the wealthy member countries be used to refinance the previous borrowing of the weaker member countries, and is politically
controversial.
</item 36>

<item 37>
Federal Reserve
The U.S. Congress established three key objectives for monetary policy in the Federal Reserve Act: maximizing employment, stabilizing prices, and moderating
long - term interest rates. The first two objectives are sometimes referred to as the Federal Reserve's dual mandate. Its duties have expanded over the years,
and currently also include supervising and regulating banks, maintaining the stability of the financial system, and providing financial services to depository
institutions, the U.S. government, and foreign official institutions. The Fed conducts research into the economy and provides numerous publications, such as the
Beige Book and the FRED database.
</item 37>

<item 38>
Sigmar Gabriel
Sigmar Hartmut Gabriel (born 12 September 1959) is a German politician who was Minister for Foreign Affairs from 2017 to 2018 and Vice-Chancellor of Germany
from 2013 to 2018. He was Leader of the Social Democratic Party of Germany (SPD) from 2009 to 2017, which made him the party's longest-serving leader since
Willy Brandt. He was the Federal Minister of the Environment from 2005 to 2009 and the Federal Minister for Economic Affairs and Energy from 2013 to 2017. From
1999 to 2003 Gabriel was Prime Minister of Lower Saxony.
</item 38>

<item 39>
Angela Merkel
Merkel was born in Hamburg in then-West Germany and moved to East Germany as an infant when her father, a Lutheran clergyman, received a pastorate in Perleberg.
She obtained a doctorate in quantum chemistry in 1986 and worked as a research scientist until 1989. Merkel entered politics in the wake of the Revolutions of
1989, and briefly served as a deputy spokesperson for the first democratically elected East German Government headed by Lothar de Maizière in 1990. Following
German reunification in 1990, Merkel was elected to the Bundestag for the state of Mecklenburg-Vorpommern, and has been reelected ever since. As the protégée of
Chancellor Helmut Kohl, Merkel was appointed as the Federal Minister for Women and Youth in Kohl's government in 1991, and became the Federal Minister for the
Environment, Nature Conservation and Nuclear Safety in 1994. After her party lost the federal election in 1998, Merkel was elected Secretary-General of the CDU
before becoming the party's first female leader two years later in the aftermath of a donations scandal that toppled Wolfgang Schäuble.
</item 39>

<item 40>
Vincenzo Lavarra
Vincenzo Lavarra (born January 27, 1954) is an Italian politician and a Member of the European Parliament. He is a member of the Democrats of the Left (DS),
which is a part of the Socialist Group in the European Parliament. Lavarra is a member of the Committee on Industry, Research and Energy and the delegation for
relations with the countries of Southeast Asia and the Association of Southeast Asian Nations. He is a substitute on the Committee on Agriculture and Rural
Development and the delegation for relations with the People's Republic of China.
</item 40>

<item 41>
Vice President of the United States
The vice president is a statutory member of the National Security Council under the National Security Act of 1947, and through the 25th Amendment is the highest
- ranking official in the presidential line of succession in the executive branch of the federal government. The executive power of both the vice president and
the president is granted under Article Two, Section One of the Constitution. The vice president is indirectly elected, together with the president, to a four -
year term of office by the people of the United States through the Electoral College. The Office of the Vice President of the United States assists and
organizes the vice president's official functions.
</item 41>

<item 42>
European Central Bank
The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The
basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations,
to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments
system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its
Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB
beforehand.
</item 42>

<item 43>
European Rapid Operational Force
The European Rapid Operational Force (EUROFOR) was a multinational rapid reaction force composed of forces from four states of the European Union: Italy,
France, Portugal and Spain. It had a permanent staff capable of commanding operations, involving commitments of up to a Light Division in size. Eurofor was
formed in May 1995 in Lisbon, and was answerable to the Western European Union (WEU) directly. It was tasked with performing Petersberg tasks, including
humanitarian, peacekeeping and peace enforcement missions. With the merger of several WEU elements into the European Union, Eurofor had by and large become part
of the Common Security and Defence Policy. It was eventually transformed into an EU Battlegroup and was on standby from 1 July until 31 December 2011. On 2 July
2012, Eurofor was dissolved.
</item 43>

<item 44>
President of the Senate
The Vice President of the United States is assigned the responsibility of presiding over the Senate and designated as its president by the United States
Constitution. The vice president, as President of the Senate, has the authority (ex officio, for he or she is not an elected member of the Senate) to cast a tie
- breaking vote. Other than this, the rules of the Senate grant its president very little power (in contrast to the powerful office of Speaker of the House of
Representatives).
</item 44>

<item 45>
Tanzania
In a June 2008 speech, President and CEO of the New York Federal Reserve Bank Timothy Geithner—who in 2009 became Secretary of the United States Treasury—placed
significant blame for the freezing of credit markets on a "run" on the entities in the "parallel" banking system, also called the shadow banking system. These
entities became critical to the credit markets underpinning the financial system, but were not subject to the same regulatory controls. Further, these entities
were vulnerable because of maturity mismatch, meaning that they borrowed short-term in liquid markets to purchase long-term, illiquid and risky assets. This
meant that disruptions in credit markets would make them subject to rapid deleveraging, selling their long-term assets at depressed prices. He described the
significance of these entities:
</item 45>

<item 46>
Czech language
Czech, the official language of the Czech Republic (a member of the European Union since 2004), is one of the EU's official languages and the 2012 Eurobarometer
survey found that Czech was the foreign language most often used in Slovakia. Economist Jonathan van Parys collected data on language knowledge in Europe for
the 2012 European Day of Languages. The five countries with the greatest use of Czech were the Czech Republic (98.77 percent), Slovakia (24.86 percent),
Portugal (1.93 percent), Poland (0.98 percent) and Germany (0.47 percent).
</item 46>

<item 47>
Estonia
Estonia is a parliamentary representative democratic republic in which the Prime Minister of Estonia is the head of government and which includes a multi-party
system. The political culture is stable in Estonia, where power is held between two and three parties that have been in politics for a long time. This situation
is similar to other countries in Northern Europe. The former Prime Minister of Estonia, Andrus Ansip, is also Europe's longest-serving Prime Minister (from 2005
until 2014). The current Estonian Prime Minister is Taavi Rõivas, who is the former Minister of Social Affairs and the head of the Estonian Reform Party.
</item 47>

<item 48>
Bernd Hüttemann
Bernd Hüttemann (born December 8, 1970 in Paderborn) is Vice President of the European Movement International and Secretary General of the European Movement
Germany.
</item 48>

<item 49>
President of the International Olympic Committee
President of the International Olympic Committee Président du Comité international olympique Olympic rings Incumbent Thomas Bach since 10 September 2013
International Olympic Committee Style His Excellency Member of IOC Executive Board Residence Lausanne Palace Seat IOC Headquarters, Lausanne, Switzerland
Appointer IOC Session Elected by the IOC Members by secret ballot Term length Eight years Renewable once for four years Constituting instrument Olympic Charter
Formation 1894 First holder Demetrius Vikelas Website International Olympic Committee
</item 49>

<item 50>
European Central Bank
From late 2009 a handful of mainly southern eurozone member states started being unable to repay their national Euro-denominated government debt or to finance
the bail-out of troubled financial sectors under their national supervision without the assistance of third parties. This so-called European debt crisis began
after Greece's new elected government stopped masking its true indebtedness and budget deficit and openly communicated the imminent danger of a Greek sovereign
default. Seeing a sovereign default in the eurozone as a shock, the general public, international and European institutions, and the financial community started
to intensively reassess the economic situation and creditworthiness of eurozone states. Those eurozone states being assessed as not financially sustainable
enough on their current path, faced waves of credit rating downgrades and rising borrowing costs including increasing interest rate spreads. As a consequence,
the ability of these states to borrow new money to further finance their budget deficits or to refinance existing unsustainable debt levels was strongly
reduced.
</item 50>
=== END ITEM id=415d33a8144cf6af ===
