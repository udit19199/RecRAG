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

=== ITEM id=b89a05462375d7dc ===
Gold sentences and facts:
Sentence 0: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 0.0: The Right Stuff Records is a reissue record label.
  Fact 0.1: The Right Stuff Records was part of EMI.
  Fact 0.2: EMI is now owned by Universal Music Group.
  Fact 0.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 1: 19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records. In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the music label for American Idol by UMG's Interscope-Geffen-A&M Records.
  Fact 1.0: 19 Recordings is a recording label owned by 19 Entertainment.
  Fact 1.1: 19 Recordings currently holds the rights to phonographic material recorded by all the contestants.
  Fact 1.2: 19 originally partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings.
  Fact 1.3: The recordings were distributed through BMG's labels RCA Records, Arista Records, J Records, and Jive Records.
  Fact 1.4: In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment.
  Fact 1.5: From 2008-2010, Sony Music handled the distribution following its acquisition of BMG.
  Fact 1.6: Sony Music was partnered with American Idol and distributed its music.
  Fact 1.7: In 2010, Sony was replaced as the music label for American Idol by UMG's Interscope-Geffen-A&M Records.
Sentence 2: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 2.0: Sony Music Entertainment Inc. is sometimes known as Sony Music or by the initials SME.
  Fact 2.1: Sony Music Entertainment Inc. is an American music corporation.
  Fact 2.2: Sony Music Entertainment Inc. is managed and operated by Sony Corporation of America (SCA).
  Fact 2.3: Sony Corporation of America is a subsidiary of the Japanese conglomerate Sony Corporation.
  Fact 2.4: In 1929, the enterprise was first founded as American Record Corporation (ARC).
  Fact 2.5: In 1938, ARC was renamed Columbia Recording Corporation, following ARC's acquisition by CBS.
  Fact 2.6: In 1966, the company was reorganized to become CBS Records.
  Fact 2.7: In 1987, Sony Corporation of Japan bought the company.
  Fact 2.8: In 1991, Sony Corporation of Japan renamed the company SME.
  Fact 2.9: Sony Music Entertainment is the world's second largest recorded music company, after Universal Music Group.
Sentence 3: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 3.0: Santa Monica was long inhabited by the Tongva people.
  Fact 3.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 3.2: The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà.
  Fact 3.3: The Portolà party camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769.
  Fact 3.4: There are two different versions of how the city was named.
  Fact 3.5: One version says Santa Monica was named in honor of the feast day of Saint Monica, mother of Saint Augustine.
  Fact 3.6: Saint Monica's feast day is actually May 4.
  Fact 3.7: Another version says Santa Monica was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs).
  Fact 3.8: The springs were reminiscent of the tears that Saint Monica shed over her son's early impiety.

Retrieved items:
<item 1>
Harley-Davidson
In 1981, AMF sold the company to a group of 13 investors led by Vaughn Beals and Willie G. Davidson for $80 million. Inventory was strictly controlled using the
just - in - time system.
</item 1>

<item 2>
Spice trade
The first country to attempt to circumnavigate Africa was Portugal, which had, since the early 15th century, begun to explore northern Africa under Henry the
Navigator. Emboldened by these early successes and eyeing a lucrative monopoly on a possible sea route to the Indies the Portuguese first crossed the Cape of
Good Hope in 1488 on an expedition led by Bartolomeu Dias. Just nine years later in 1497 on the orders of Manuel I of Portugal, four vessels under the command
of navigator Vasco da Gama rounded the Cape of Good Hope, continuing to the eastern coast of Africa to Malindi to sail across the Indian Ocean to Calicut, on
the Malabar Coast. in south India -- the capital of the local Zamorin rulers. The wealth of the Indies was now open for the Europeans to explore; the Portuguese
Empire was the earliest European seaborne empire to grow from the spice trade.
</item 2>

<item 3>
British Empire
The foundations of the British Empire were laid when England and Scotland were separate kingdoms. In 1496 King Henry VII of England, following the successes of
Spain and Portugal in overseas exploration, commissioned John Cabot to lead a voyage to discover a route to Asia via the North Atlantic. Cabot sailed in 1497,
five years after the European discovery of America, and although he successfully made landfall on the coast of Newfoundland (mistakenly believing, like
Christopher Columbus, that he had reached Asia), there was no attempt to found a colony. Cabot led another voyage to the Americas the following year but nothing
was heard of his ships again.
</item 3>

<item 4>
Equity Music Group
Equity Music Group was an American country music record label founded in 2003 by singer Clint Black. The label was distributed by Koch Entertainment (now E1
Entertainment).
</item 4>

<item 5>
Bone Thugs-n-Harmony
Due to conflicts within the group, longtime members Krayzie Bone and Wish Bone officially left the group in April 2011 to work with their independent label, The
Life Entertainment. They would later return, officially re-unifying the group. In August 2013, however, Layzie Bone announced that he would be stepping aside to
work more on his solo career. In the same month, BTNH signed with eOne Entertainment (formerly known as Koch Records), who they had previously partnered with to
release 2006's Thug Stories. Layzie Bone has since re-united with the group. On April 28th the entire group performed a show in Biloxi, MS along with Juvenile &
Nelly. On June 1st of 2018, Bone Thugs will be reuniting for a show just outside Boston, Massachusetts, at the Wonderland Ballroom in Revere, MA.
</item 5>

<item 6>
Imperialism
Britain's imperialist ambitions can be seen as early as the sixteenth century. In 1599 the British East India Company was established and was chartered by Queen
Elizabeth in the following year. With the establishment of trading posts in India, the British were able to maintain strength relative to others empires such as
the Portuguese who already had set up trading posts in India. In 1767 political activity caused exploitation of the East India Company causing the plundering of
the local economy, almost bringing the company into bankruptcy.
</item 6>

<item 7>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 7>

<item 8>
Great Wolf Resorts
Black Wolf Lodge was founded in 1997 by brothers Jack and Andrew ``Turk ''Waterman, the original owners of Noah's Ark water park in Wisconsin Dells, Wisconsin.
Black Wolf Lodge was purchased by The Great Lakes Company in 1999. Later that year, founders Marc Vaccaro and Bruce Neviaser changed the name to Great Wolf
Lodge and the company headquarters were established in Madison, Wisconsin. In 2001, the company built a second location in Sandusky, Ohio, and named it Great
Bear Lodge. When a third location opened in 2003, the decision was made to place all future parks under the Great Wolf Lodge banner. The name of the Ohio
location was changed to Great Wolf Lodge in 2004. The chain has since added twelve additional locations and has one in development.
</item 8>

<item 9>
Webex
Subrah Iyar, and Min Zhu founded WebEx in 1995. Neel Kamal co-created the video conference call software under the name VideoTouch, which was later renamed to
WebEx. (The WebEx name was origninally trademarked by Mark Eppley of Traveling Software for an offline browser software product originally developed and named
by a company called "Milktruck". Zhu had co-founded Future Labs (one of the first companies to produce multi-point document-collaboration software) in 1991. Zhu
met Iyar, then a vice-president and general manager of Quarterdeck, when Quarterdeck acquired Future Labs in 1996. Iyar became president of Future Labs, which
had become a Quarterdeck subsidiary, and the same year Iyar and Zhu went on to co-found WebEx. On March 15, 2007, Cisco Systems announced it would acquire WebEx
for $3.2 billion.
</item 9>

<item 10>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 10>

<item 11>
Miller Brewing Company
The Miller Brewing Company is an American beer brewing company headquartered in Milwaukee, Wisconsin. The company has brewing facilities in Albany, Georgia;
Chippewa Falls, Wisconsin; Fort Worth, Texas; Irwindale, California; Milwaukee, Wisconsin; and Trenton, Ohio. On July 1, 2008, SABMiller formed MillerCoors, a
joint venture with rival Molson Coors to consolidate the production and distribution of its products in the United States, with each parent company's corporate
operations and international operations to remain separate and independent of the joint venture.
</item 11>

<item 12>
Martin Marietta
The Martin Marietta Corporation was an American company founded in 1961 through the merger of Glenn L. Martin Company and American Marietta Corporation. The
combined company became a leader in chemicals, aerospace, and electronics. In 1995, it merged with Lockheed Corporation to form Lockheed Martin.
</item 12>

<item 13>
Delta DMD
Delta DMD (), a subsidiary company of Delta Holding, is an importer and wholesaler of food and beauty products with headquarters in Belgrade, Serbia. It is also
operating in neighboring Montenegro. It was founded in 1997, and has around 340 employees.
</item 13>

<item 14>
Dell
Dell announced a change campaign called "Dell 2.0," reducing the number of employees and diversifying the company's products. While chairman of the board after
relinquishing his CEO position, Michael Dell still had significant input in the company during Rollins' years as CEO. With the return of Michael Dell as CEO,
the company saw immediate changes in operations, the exodus of many senior vice-presidents and new personnel brought in from outside the company. Michael Dell
announced a number of initiatives and plans (part of the "Dell 2.0" initiative) to improve the company's financial performance. These include elimination of
2006 bonuses for employees with some discretionary awards, reduction in the number of managers reporting directly to Michael Dell from 20 to 12, and reduction
of "bureaucracy". Jim Schneider retired as CFO and was replaced by Donald Carty, as the company came under an SEC probe for its accounting practices.
</item 14>

<item 15>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 15>

<item 16>
Biltmore Records
Biltmore Records was a United States based record label active from 1949 through 1951. The label was headquartered in New York City. Biltmore Records were often
reissues of recordings no longer in the catalogues of other labels. When RCA Victor found out that Biltmore were making unauthorized reissues of material
originally recorded by Victor, they sued Biltmore, putting Biltmore out of business.
</item 16>

<item 17>
Burning Man
Burning Man is organized by the Burning Man Project, a non-profit organization that, in 2014, succeeded a for - profit limited liability company (Black Rock
City, LLC) that was formed in 1997 to represent the event's organizers, and is now considered a subsidiary of the non-profit organization. In 2010, 51,515
people attended Burning Man. Attendance in 2011 was capped at 50,000 participants and the event sold out on July 24; the attendance rose to 70,000 in 2015.
Smaller regional events inspired by the principles of Burning Man have been held internationally; some of these events are also officially endorsed by the
Burning Man Project as regional branches of the event.
</item 17>

<item 18>
Seattle
Seattle remained the corporate headquarters of Boeing until 2001, when the company separated its headquarters from its major production facilities; the
headquarters were moved to Chicago. The Seattle area is still home to Boeing's Renton narrow-body plant (where the 707, 720, 727, and 757 were assembled, and
the 737 is assembled today) and Everett wide-body plant (assembly plant for the 747, 767, 777, and 787). The company's credit union for employees, BECU, remains
based in the Seattle area, though it is now open to all residents of Washington.
</item 18>

<item 19>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 19>

<item 20>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 20>

<item 21>
Guitar Center
Guitar Center is an American music retailer chain. It is the largest company of its kind in the United States, with 269 locations. Its headquarters is in
Westlake Village, California.
</item 21>

<item 22>
David A. Galloway
David A. Galloway (born 1943), a Canadian, was the CEO of Torstar and was chairman of the board of Bank of Montreal from 2004 to 2012, which is also known as
BMO Financial Group.
</item 22>

<item 23>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 23>

<item 24>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 24>

<item 25>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 25>

<item 26>
Dell
Dell was the first company to publicly state a timeline for the elimination of toxic polyvinyl chloride (PVC) and brominated flame retardants (BFRs), which it
planned to phase out by the end of 2009. It revised this commitment and now aims to remove these toxics by the end of 2011 but only in its computing products.
In March 2010, Greenpeace activists protested at Dell offices in Bangalore, Amsterdam and Copenhagen calling for Dell’s founder and CEO Michael Dell to ‘drop
the toxics’ and claiming that Dell’s aspiration to be ‘the greenest technology company on the planet’ was ‘hypocritical’. Dell has launched its first products
completely free of PVC and BFRs with the G-Series monitors (G2210 and G2410) in 2009.
</item 26>

<item 27>
Manoj Bhargava
Manoj Bhargava is an Indian American businessman and philanthropist. He is the founder and CEO of Innovations Ventures LLC (dba Living Essentials LLC), the
company known for producing the 5 - hour Energy drink. By 2012 the brand had grown to do an estimated $1 billion in sales. In 2015, Bhargava pledged 99% of his
net worth to improving the well - being of the world's less fortunate.
</item 27>

<item 28>
Dell
Dell previously had its headquarters in the Arboretum complex in northern Austin, Texas. In 1989 Dell occupied 127,000 square feet (11,800 m2) in the Arboretum
complex. In 1990, Dell had 1,200 employees in its headquarters. In 1993, Dell submitted a document to Round Rock officials, titled "Dell Computer Corporate
Headquarters, Round Rock, Texas, May 1993 Schematic Design." Despite the filing, during that year the company said that it was not going to move its
headquarters. In 1994, Dell announced that it was moving most of its employees out of the Arboretum, but that it was going to continue to occupy the top floor
of the Arboretum and that the company's official headquarters address would continue to be the Arboretum. The top floor continued to hold Dell's board room,
demonstration center, and visitor meeting room. Less than one month prior to August 29, 1994, Dell moved 1,100 customer support and telephone sales employees to
Round Rock. Dell's lease in the Arboretum had been scheduled to expire in 1994.
</item 28>

<item 29>
North British and Mercantile Insurance
The North British and Mercantile Insurance Company was a British-based company founded in 1809 in Edinburgh and absorbed as a subsidiary of the Commercial Union
in 1959. The company was also known as the North British Insurance Company, North British Fire Office and North British Fire Insurance Company.
</item 29>

<item 30>
Sony Music
In 1929, ARC was founded through a merger of several smaller record companies, which, ultimately, transformed into one enterprise known as SME. In the depths of
the Great Depression, the Columbia Phonograph Company (founded in 1888) in the U.S. (including its Okeh Records subsidiary) was acquired by ARC in 1934.
</item 30>

<item 31>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 31>

<item 32>
McAfee
On January 4, 2006, the Securities and Exchange Commission filed suit against McAfee for overstating its 1998–2000 net revenue by US$622,000,000. Without
admitting any wrongdoing, McAfee simultaneously settled the complaint, and agreed to pay a $50 million penalty and rework its accounting practices. The fine was
for accounting fraud; known as channel stuffing that served to inflate their revenue to their investors.
</item 32>

<item 33>
Robert J. Bach
Robert J. Bach (born December 31, 1961), commonly known as Robbie Bach, was the President of Entertainment & Devices Division at Microsoft. He led the division
that was responsible for the Xbox, Xbox 360, Zune, Games for Windows, Windows Phone and the Microsoft TV platform. After 22 years at Microsoft, Robbie announced
his retirement from Microsoft effective in the fall of 2010. Robbie now speaks to corporate, academic and civic groups across the country and in 2015 completed
his first book, Xbox Revisited: A Game Plan for Corporate and Civic Renewal.
</item 33>

<item 34>
Brunswick Boat Group
The Brunswick Boat Group, headquartered in Knoxville, Tennessee, United States, is the largest maker of pleasure boats in the world. The company's net sales
were US$1.7 billion in 2008, and US$1.0 billion in 2012. The Boat Group makes Sea Ray, Bayliner and Meridian pleasure boats; Boston Whaler offshore fishing
boats; and Crestliner, Cypress Cay, Harris (formerly FloteBote), Lowe, Lund, Princecraft fishing, deck and pontoon boats. Brunswick is one of the largest boat
makers by units in Europe, with Quicksilver, Uttern and Valiant boat brands. In New Zealand, Brunswick also owns the Rayglass boat brand. Brunswick markets its
specialty boats through Brunswick Commercial and Government Products. Attwood and Kellogg boat parts and accessories, once a part of the group, are now a part
of the Mercury Marine group.
</item 34>

<item 35>
First Battle of Mesilla
Following the secession of Texas in February 1861 and its joining the Confederacy, a battalion of the 2nd Texas Mounted Rifles under Lieutenant Colonel John R.
Baylor was sent to occupy the series of forts along the western Texas frontier which had been abandoned by the Union Army. Baylor's orders from the Department
of Texas commander, Colonel Earl Van Dorn, allowed him to advance into New Mexico in order to attack the Union forts along the Rio Grande if he thought the
situation called for such measures. Convinced that the Union force at Fort Fillmore would soon attack, Baylor decided to take the initiative and launch an
attack of his own.
</item 35>

<item 36>
East India Company
By 1803, at the height of its rule in India, the British East India company had a private army of about 260,000 -- twice the size of the British Army, with
Indian revenues of £13,464,561, and expenses of £14,017,473. The company eventually came to rule large areas of India with its private armies, exercising
military power and assuming administrative functions. Company rule in India effectively began in 1757 and lasted until 1858, when, following the Indian
Rebellion of 1857, the Government of India Act 1858 led to the British Crown's assuming direct control of the Indian subcontinent in the form of the new British
Raj.
</item 36>

<item 37>
McAfee's Benchmark
McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky. The
full name of the brand that appears on the bottle is "McAfee's Benchmark Old No. 8 Brand" (with "Benchmark" rendered in much larger letters than the rest). The
primary brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon aged "at least 36 months" according to its label.
</item 37>

<item 38>
Red Bull
In 1992 the product expanded to international markets: Hungary and Slovenia. It entered the United States via California in 1997 and the Middle East in 2000. In
2008, Forbes magazine listed both Chaleo and Mateschitz as the 250th richest people in the world with an estimated net worth of US $4 billion.
</item 38>

<item 39>
Mark Lehner
Mark Lehner is an American archaeologist with more than 30 years of experience excavating in Egypt. He was born in North Dakota in 1950. His approach, as
director of Ancient Egypt Research Associates (AERA), is to conduct interdisciplinary archaeological investigation. Every excavated object is examined by
specialists to create an overall picture of an archaeological site—from the buildings down to the pollen spores. His international team currently runs the Giza
Plateau Mapping Project, excavating and mapping the ancient city of the builders of the Giza pyramid complex, which dates to the fourth dynasty of Egypt. He
discovered that Pyramid G1-a, one of the subsidiary pyramids of the Great Pyramid, belonged to Hetepheres I; it was originally thought to belong to Queen
Meritites I.
</item 39>

<item 40>
John Cabot
John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the
commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To
mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as
representing Cabot's first landing site. However, alternative locations have also been proposed.
</item 40>

<item 41>
Boiron
Boiron () is a manufacturer of homeopathic products, headquartered in France and with an operating presence in 59 countries worldwide. It is the largest
manufacturer of homeopathic products in the world. In 2004, it employed a workforce of 2,779 and had a turnover of € 313 million. It is currently a member of
the CAC Small 90 stock index.
</item 41>

<item 42>
Old Fort Providence
Old Fort Providence, located near the mouth of Yellowknife Bay, Northwest Territories, Canada, was one of the first fur trading outposts on Great Slave Lake.
Peter Pond of the North West Company first proposed trading with the Dene around Great Slave Lake in 1786. In 1789, Alexander Mackenzie initiated a period of
trade with the Yellowknives and Tłı̨chǫ (formerly known as Dogrib) Dene and instructed his assistant, Laurent Leroux, to start a trading post in this area. The
post was not a major centre for fur trading and was used primarily as a supply centre for other, more important trading posts or expeditions. It served, for
example, as a base of supply for Sir John Franklin's Coppermine expedition towards the Arctic Ocean in 1820. It was located within a productive fishery used for
generations by the Dene around Yellowknife Bay and helped supply meat and fish for traders at Great Slave Lake. The Hudson's Bay Company took over the post in
1821 after the demise of the North West Company, but the settlement was in decline and it closed in 1823.
</item 42>

<item 43>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 43>

<item 44>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 44>

<item 45>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Farnham, Surrey, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 45>

<item 46>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 46>

<item 47>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Manchester, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 47>

<item 48>
Hirox
Hirox (ハイロックス) is a lens company in Tokyo, Japan that created the first digital microscope in 1985. This company is now known as Hirox Co Ltd. Hirox's main
industry is digital microscopes, but still makes the lenses for a variety of items including rangefinders.
</item 48>

<item 49>
Battle of the Bay of Biscay
The Battle of the Bay of Biscay was a naval action that took place on 28 December 1943 during World War II as part of the Atlantic campaign. The battle took
place in the Bay of Biscay between two light cruisers of the British Royal Navy, and a destroyer and a torpedo boat flotilla of the German Kriegsmarine hoping
to intercept and escort a blockade runner. The battle was fought as part of the Allied Operation Stonewall which was to intercept German blockade runners off
the west coast of France. In the confused action that followed the two British cruisers HMS "Enterprise" and HMS "Glasgow" respectively sank "T26", together
with her sister ship "T25" and the destroyer "Z27".
</item 49>

<item 50>
Northwest Passage
The first recorded attempt to discover the Northwest Passage was the east - west voyage of John Cabot in 1497, sent by Henry VII in search of a direct route to
the Orient. In 1524, Charles V sent Estêvão Gomes to find a northern Atlantic passage to the Spice Islands. An English expedition was launched in 1576 by Martin
Frobisher, who took three trips west to what is now the Canadian Arctic in order to find the passage. Frobisher Bay, which he first charted, is named after him.
</item 50>

<item 51>
Board of Longitude
The Commissioners for the Discovery of the Longitude at Sea, or more popularly Board of Longitude, was a British government body formed in 1714 to administer a
scheme of prizes intended to encourage innovators to solve the problem of finding longitude at sea.
</item 51>

<item 52>
Café Coffee Day
Coffee Day Global Limited Cafe Coffee Day logo Trading name Café Coffee Day Type Subsidiary of Coffee Day Enterprises Limited Traded as BSE: 539436 NSE:
COFFEEDAY (parent company) ISIN INE335K01011 Industry Coffeehouse Founded 1996; 22 years ago (1996) Headquarters Coffee Day Square, Vittal Mallya Road,
Bengaluru, Karnataka, India Number of locations 1,556 (17 October 2015) Area served India, Austria, Czech Republic, Malaysia and Egypt Key people V.G.
Siddhartha (Chairman) Products Coffee Tea Pastries cappuccino beverages Smoothies Revenue ₹13.26 billion (US $210 million) (2015) Number of employees 5000 +
Parent Coffee Day Enterprises Limited Subsidiaries Café Emporio Coffee Day Fresh 'n Ground Coffee Day Xpress Coffee Day Take Away Coffee Day Exports Coffee Day
Perfect Coffee Day Beverages Website www.cafecoffeeday.com
</item 52>

<item 53>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 53>

<item 54>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 54>

<item 55>
Bruce Davidson (photographer)
Bruce Landon Davidson (born September 5, 1933) is an American photographer. He has been a member of the Magnum Photos agency since 1958. His photographs,
notably those taken in Harlem, New York City, have been widely exhibited and published. He is known for photographing communities usually hostile to outsiders.
</item 55>

<item 56>
Brian Moynihan
Brian Thomas Moynihan (born October 19, 1959) is an American lawyer, businessman and the chairman and CEO of Bank of America. He joined the board of directors,
following his promotion to president and CEO in 2010.
</item 56>

<item 57>
Royal Dutch Shell
In November 2004, following a period of turmoil caused by the revelation that Shell had been overstating its oil reserves, it was announced that the Shell Group
would move to a single capital structure, creating a new parent company to be named Royal Dutch Shell plc, with its primary listing on the London Stock
Exchange, a secondary listing on the Amsterdam Stock Exchange, its headquarters and tax residency in The Hague, Netherlands and its registered office in London.
The unification was completed on 20 July 2005 and the original owners delisted their companies from the respective exchanges. On 20 July 2005, the Shell
Transport & Trading Company plc was delisted from the LSE, where as, Royal Dutch Petroleum Company from NYSE on 18 November 2005. The shares of the company were
issued at a 60/40 advantage for the shareholders of Royal Dutch in line with the original ownership of the Shell Group.
</item 57>

<item 58>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 58>

<item 59>
Mount McCallum
Mount McCallum () is a peak rising to about immediately northwest of the Mount Marwick, in the Explorers Range of the Bowers Mountains in Antarctica. Following
a proposal by M.G. Laird, leader of a New Zealand Antarctic Research Programme geological party to the area, 1981–82, the mountain was named after New Zealand
scientist and mountaineer G. McCallum, who worked in Antarctica in the 1963–64 season, and who perished in an avalanche on Mount Ruapehu, New Zealand, in 1981.
</item 59>

<item 60>
Dell
Dell was listed at number 51 in the Fortune 500 list, until 2014. After going private in 2013, the newly confidential nature of its financial information
prevents the company from being ranked by Fortune. In 2014 it was the third largest PC vendor in the world after Lenovo and HP. Dell is currently the #1 shipper
of PC monitors in the world. Dell is the sixth largest company in Texas by total revenue, according to Fortune magazine. It is the second largest non-oil
company in Texas – behind AT&T – and the largest company in the Greater Austin area. It was a publicly traded company (NASDAQ: DELL), as well as a component of
the NASDAQ-100 and S&P 500, until it was taken private in a leveraged buyout which closed on October 30, 2013.
</item 60>

<item 61>
East India Company
During its first century of operation, the focus of the company was trade, not the building of an empire in India. Company interests turned from trade to
territory during the 18th century as the Mughal Empire declined in power and the East India Company struggled with its French counterpart, the French East India
Company (Compagnie française des Indes orientales) during the Carnatic Wars of the 1740s and 1750s. The battles of Plassey and Buxar, in which the British
defeated the Bengali powers, left the company in control of Bengal and a major military and political power in India. In the following decades it gradually
increased the extent of the territories under its control, controlling the majority of the Indian subcontinent either directly or indirectly via local puppet
rulers under the threat of force by its Presidency armies, much of which were composed of native Indian sepoys.
</item 61>

<item 62>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 62>

<item 63>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 63>

<item 64>
Red Bull
In 1992, the product expanded to international markets: Hungary and Slovenia. It entered the United States via California in 1997 and the Middle East in 2000.
In 2008, Forbes magazine listed both Chaleo and Mateschitz as the 250th richest people in the world with an estimated net worth of US $4 billion.
</item 64>

<item 65>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 65>

<item 66>
Tejo Power Station (history)
The location chosen for this new building was plotted where the original Tejo Power Station still stood. Despite being made up of a combination of workshops and
warehouses, before demolishing it, a new location had to be found to accommodate these roles that were complementary but indispensable to the plant's operation.
Thus the decision was made to purchase the property and buildings where the old sugar refinery Senna Sugar Estates, Ltd. (owned by the "Companhia de Açúcar de
Moçambique" - Mozambique Sugar Company¬) used to lie, located on the power station's east side.
</item 66>

<item 67>
Sony Music
Wallerstein, who was promoted at the end of 1947 from president to chairman of the record company, restored Columbia's status as a leading record company and
spearheaded the successful introduction of the long playing (LP) record before he retired as Columbia's chairman in 1951. James Conkling then became head of
Columbia Records. Also in 1951, Columbia severed its ties with the EMI-owned record label of the same name and began a UK distribution deal with Philips
Records, whereas Okeh Records continued to be distributed by EMI on the Columbia label.
</item 67>

<item 68>
Goodrich Corporation
The Goodrich Corporation, formerly the B.F. Goodrich Company, was an American aerospace manufacturing company based in Charlotte, North Carolina. Founded in
Akron, Ohio in 1870 as Goodrich, Tew & Co. by Dr. Benjamin Franklin Goodrich. The company name was changed to the ``B.F. Goodrich Company ''in 1880, to
BFGoodrich in the 1980s, and to`` Goodrich Corporation'' in 2001.
</item 68>

<item 69>
Pedro Álvares Cabral
Although the previous expedition of Vasco da Gama to India, on its sea route, had recorded signs of land west of the southern Atlantic Ocean (in 1497), Cabral
is regarded as the first captain who ever touched four continents, leading the first expedition that united Europe, Africa, America, and Asia.
</item 69>

<item 70>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 70>

<item 71>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 71>

<item 72>
Cargo 360
On July 30, 2007 Oak Hill Capital Partners acquired Southern Air and merged the two airlines into one, giving birth to Southern Air Holdings, Inc. Consequently,
Cargo 360 was absorbed into Southern Air in January 2008 and ceased operating under its own colors.
</item 72>

<item 73>
Mount Bosworth
Mount Bosworth is located in the Canadian Rockies on the border of Alberta and British Columbia. The mountain is situated immediately northwest of Kicking Horse
Pass and straddles the shared border of Banff National Park with Yoho National Park. It was named in 1903 after George Morris Bosworth, an executive and
long-time employee of the Canadian Pacific Railway.
</item 73>

<item 74>
Money Monster
Flamboyant television financial expert Lee Gates is in the midst of the latest edition of his show, Money Monster. Less than 24 hours earlier, IBIS Clear
Capital's stock inexplicably cratered, apparently due to a glitch in a trading algorithm, costing investors $800 million. Lee planned to have IBIS CEO Walt
Camby appear for an interview about the crash, but Camby unexpectedly left for a business trip to Geneva.
</item 74>

<item 75>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 75>

<item 76>
John Deere World Headquarters
The John Deere World Headquarters is a complex of four buildings located on 1,400 acres (5.7 km²) of land at One John Deere Place, Moline, Illinois, United
States. The complex serves as corporate headquarters for John Deere.
</item 76>

<item 77>
David Melgueiro
David Melgueiro (Porto, ? – Porto, 1673?) is supposed to have been a Portuguese navigator and explorer. He allegedly sailed across the Northeast Passage in 1660
by travelling from Japan to Portugal through the Arctic Ocean at a time when Portuguese vessels were banned from Japan.
</item 77>

<item 78>
John Holland Group
The John Holland Group is a construction, tunnelling, rail, building and services provider with operations in Australia, New Zealand, South East Asia and the
Middle East. Headquartered in Melbourne, it is a 100% owned subsidiary of China Communications Construction Company, a Chinese state owned enterprise.
</item 78>

<item 79>
British Empire
England's first permanent settlement in the Americas was founded in 1607 in Jamestown, led by Captain John Smith and managed by the Virginia Company. Bermuda
was settled and claimed by England as a result of the 1609 shipwreck there of the Virginia Company's flagship, and in 1615 was turned over to the newly formed
Somers Isles Company. The Virginia Company's charter was revoked in 1624 and direct control of Virginia was assumed by the crown, thereby founding the Colony of
Virginia. The London and Bristol Company was created in 1610 with the aim of creating a permanent settlement on Newfoundland, but was largely unsuccessful. In
1620, Plymouth was founded as a haven for puritan religious separatists, later known as the Pilgrims. Fleeing from religious persecution would become the motive
of many English would-be colonists to risk the arduous trans-Atlantic voyage: Maryland was founded as a haven for Roman Catholics (1634), Rhode Island (1636) as
a colony tolerant of all religions and Connecticut (1639) for Congregationalists. The Province of Carolina was founded in 1663.
</item 79>

<item 80>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 80>

<item 81>
Capital Bars
Capital Bars plc (formerly known as Break for the Border Group plc) is an Irish leisure company based in Dublin. Its core business is the acquisition,
development and operation of bars, hotels and restaurants, all based in Dublin city centre. Brothers Desmond and Liam O'Dwyer control the company as Joint
Managing Directors. After acquiring Capital Bars in 2001, the O’Dwyers took the company private the following year.
</item 81>

<item 82>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 82>

<item 83>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 83>

<item 84>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 84>

<item 85>
Bourne (film series)
Film U.S. release date Director Screenwriter (s) Story by Producer (s) The Bourne Identity June 14, 2002 (2002 - 06 - 14) Doug Liman Tony Gilroy and William
Blake Herron Doug Liman, Patrick Crowley and Richard N. Gladstein The Bourne Supremacy July 23, 2004 (2004 - 07 - 23) Paul Greengrass Tony Gilroy Frank
Marshall, Patrick Crowley and Paul L. Sandberg The Bourne Ultimatum August 3, 2007 (2007 - 08 - 03) Tony Gilroy, Scott Z. Burns and George Nolfi Tony Gilroy The
Bourne Legacy August 10, 2012 (2012 - 08 - 10) Tony Gilroy Tony Gilroy and Dan Gilroy Frank Marshall, Patrick Crowley, Jeffrey M. Weiner and Ben Smith Jason
Bourne July 29, 2016 (2016 - 07 - 29) Paul Greengrass Paul Greengrass and Christopher Rouse Matt Damon, Paul Greengrass, Gregory Goodman, Frank Marshall,
Jeffrey M. Weiner and Ben Smith
</item 85>

<item 86>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 86>

<item 87>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 87>

<item 88>
Chris Klaus
Christopher W. Klaus (born 1973 in Sarasota, Florida) is an American technology entrepreneur. He was founder and CTO of Internet Security Systems (ISS), a
company which he started in the early 1990s, and then sold to IBM in 2006 for $1.3B. As of 2016, he is the CEO of Kaneva, a game company which he founded in
2004, and also the main financier for multiple business accelerators in the Atlanta area.
</item 88>

<item 89>
Dominion Enterprises
Dominion Enterprises is a Norfolk, Virginia-based media and information services company for the automotive, real estate, and travel industries. It has Internet
and printed media operations. Dominion Enterprises was established in September 2006 by Landmark Media Enterprises (formerly Landmark Communications), following
a division of assets of its predecessor company, Trader Publishing, between shared owners Landmark and Cox Enterprises. In September 2017, Dominion Enterprises
sold ForRent.com to CoStar Group for $350 million in cash and $35 million worth of stock. In May 2017, Dominion Domains, division of Dominion Enterprises,
launched new website servicing the domain name industry.
</item 89>

<item 90>
PizzaExpress
PizzaExpress was floated on the London Stock Exchange in 1993 with franchises opening across the UK. UK franchises were then bought back en masse in 1996. TDR
Capital and Capricorn Associates then bought the company in 2003 turning it private again. In 2005, PizzaExpress floated on the London Stock Exchange, as part
of the Gondola Holdings PLC. It was then bought by private equity group Cinven as the Gondola Group in 2007. On 12 July 2014 it was announced that Chinese group
Hony Capital had bought PizzaExpress for £900m.
</item 90>

<item 91>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 91>

<item 92>
East India Company
The company received a Royal Charter from Queen Elizabeth I on 31 December 1600, making it the oldest among several similarly formed European East India
Companies. Wealthy merchants and aristocrats owned the company's shares. Initially the government owned no shares and had only indirect control.
</item 92>

<item 93>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 93>

<item 94>
John W. Henry
John William Henry II (born September 13, 1949) is an American businessman and investor and the founder of John W. Henry & Company, an investment management
firm. He is the principal owner of The Boston Globe, the Boston Red Sox and Liverpool Football Club and co-owner of Roush Fenway Racing. In March 2006, Boston
Magazine estimated Henry's net worth at $1.1 billion but noted that his company had recently experienced difficulties. In November 2012, the company announced
that it would stop managing clients' money by the end of the year, and Henry confirmed that total assets under the firm's management had fallen from $2.5
billion in 2006 to less than $100 million as of late 2012. As of July 2017, Forbes estimated his net worth to be $2.6 billion.
</item 94>

<item 95>
Saint Helena
In 1657, Oliver Cromwell granted the English East India Company a charter to govern Saint Helena and the following year the company decided to fortify the
island and colonise it with planters. The first governor, Captain John Dutton, arrived in 1659, making Saint Helena one of Britain's oldest colonies outside
North America and the Caribbean. A fort and houses were built. After the Restoration of the English monarchy in 1660, the East India Company received a royal
charter giving it the sole right to fortify and colonise the island. The fort was renamed James Fort and the town Jamestown, in honour of the Duke of York,
later James II of England.
</item 95>

<item 96>
2005 NATO Headquarters summit
The 2005 NATO Headquarters summit was a NATO summit held in the NATO Headquarters, Brussels, Belgium on February 22, 2005. During this summit, NATO leaders
reaffirmed their support for building stability in the Balkans, Afghanistan and Iraq, and commit to strengthening the partnership between NATO and the European
Union.
</item 96>

<item 97>
Desde El Principio
"Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had
been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to
the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con
Lola".
</item 97>

<item 98>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 98>

<item 99>
Pedro Álvares Cabral
His fleet of 13 ships sailed far into the western Atlantic Ocean, perhaps intentionally, where he made landfall on what he initially assumed to be a large
island. As the new land was within the Portuguese sphere according to the Treaty of Tordesillas, Cabral claimed it for the Portuguese Crown. He explored the
coast, realizing that the large land mass was probably a continent, and dispatched a ship to notify King Manuel I of the new territory. The continent was South
America, and the land he had claimed for Portugal later came to be known as Brazil. The fleet reprovisioned and then turned eastward to resume the journey to
India.
</item 99>

<item 100>
Guild Guitar Company
The Guild Guitar Company is a United States-based guitar manufacturer founded in 1952 by Alfred Dronge, a guitarist and music-store owner, and George Mann, a
former executive with the Epiphone Guitar Company. The brand name currently exists as a brand under Córdoba Music Group.
</item 100>
=== END ITEM id=b89a05462375d7dc ===
