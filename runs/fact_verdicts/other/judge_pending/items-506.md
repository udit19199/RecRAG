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

This file has 3 items.

=== ITEM id=96a5c4bc00134297 ===
Gold sentences and facts:
Sentence 0: In 1918 , Firestone Tire and Rubber Company of Canada was incorporated in Hamilton , Ontario and in 1922 , the first Canadian - made tire rolled off the line on September 15 . During the 1920s , Firestone produced the Oldfield tire , named for racing driver Barney Oldfield .
  Fact 0.0: Firestone Tire and Rubber Company of Canada was incorporated in 1918.
  Fact 0.1: Firestone Tire and Rubber Company of Canada was incorporated in Hamilton, Ontario.
  Fact 0.2: In 1922, the first Canadian-made tire rolled off the line on September 15.
  Fact 0.3: During the 1920s, Firestone produced the Oldfield tire.
  Fact 0.4: The Oldfield tire was named for racing driver Barney Oldfield.
Sentence 1: Bridgestone / Firestone also produces tires under the Fuzion brand name . Fuzion is a tire manufactured in China for Bridgestone / Firestone as a budget replacement tire .
  Fact 1.0: Bridgestone / Firestone also produces tires under the Fuzion brand name.
  Fact 1.1: Fuzion is a tire manufactured in China for Bridgestone / Firestone.
  Fact 1.2: Fuzion is a budget replacement tire.

Retrieved items:
<item 1>
Firestone Tire and Rubber Company
This included both general price and foreign exchange controls . When the 10 - year period came to an end in 1979 , Firestone retaliated by increasing
production , making entry less attractive . Headquarters eventually canceled expansion and failed negotiations lead to no further investments . In motorsport (
edit ) The 1911 Indianapolis 500 auto race was won by a car running Firestone tires . Firestone - shod cars won all editions of the race from 1920 to 1966 . The
company also provided tires to Formula One from 1950 to 1974 . Citing rising costs as the cause , Firestone announced its withdrawal from professional
motorsport in August 1974 with the exception of Formula 5000 and Formula One . The change was forecast to reduce Firestone 's annual race testing budget from
between $6 and $8 million dollars to around $500,000 . Shortly afterwards , Firestone extended this to a complete withdrawal by the end of the 1974 season . The
manufacturer returned in 1995 to the CART series with technical assistance from Bridgestone .
</item 1>

<item 2>
Firestone Tire and Rubber Company
The company 's ventures in Liberia have been the subject of considerable scrutiny and criticism , including a 2005 Alien Tort Claims Act case brought in
California by the International Labor Rights Fund and a 2014 investigative report by ProPublica entitled `` Firestone and the Warlord '' , and a PBS Frontline
documentary by the same name . Ford Explorer rollover problem ( edit ) Main article : Firestone and Ford tire controversy In 1996 , several state agencies in
Arizona began experiencing major issues with Firestone tires on Explorers . According to news reports , various agencies demanded new tires , and Firestone
conducted an investigation of the complaints , tested the tires and tried to assert that the tires had been abused or under - inflated . On September 6 , 2000 ,
in a statement before the U.S. Senate Appropriations Transportation subcommittee the president of the consumer advocacy group Public Citizen , Joan Claybrook ,
stated : ... There are a number of parallels between this recall in 2000 and the 1978 recall of the Firestone 500 ... there was a documented coverup by
Firestone of the 500 defect , spurred by the lack of a Firestone replacement tire .
</item 2>

<item 3>
Firestone Tire and Rubber Company
When the coverup was disclosed , the top management of the company was replaced as Firestone was severely damaged in reputation and economically . But a key
difference is that the Firestone 500 was used on passenger cars , which rarely rolled over with tire failure . NHTSA documented 41 deaths with the 500 , a
recall , involving seven million tires . The report went on to indicate that Ford also had been complicit , stating that The Ford Motor Company had instructed
Firestone to add a nylon ply to the tires it manufactured in Venezuela for additional strength and that Ford had made suspension changes to the Explorer model
available in Venezuela . Ford did not specify adding the nylon ply for U.S. - made Firestone tires nor did it change the Explorer suspension on U.S. models at
this time . Ford Explorer An abnormally high failure rate in Firestone 's Wilderness AT , Firestone ATX , and ATX II tires resulted in multiple lawsuits , as
well as an eventual mandatory recall . In 2001 Bridgestone / Firestone severed its ties to Ford citing a lack of trust .
</item 3>

<item 4>
Firestone Tire and Rubber Company
External links ( edit ) Wikimedia Commons has media related to Firestone Tire and Rubber Company . Official website Century of Progress from the Summit Memory
Project Bridgestone Corporation Subsidiaries Firestone Diversified Products Firestone Tire and Rubber Company Firestone - Apsley Rubber Company Products
Bridgestone Picnica Helmz Facilities Firestone Tyre Factory People Harvey Samuel Firestone Related Akron Firestone Non-Skids Bridgestone Arena Bridgestone
Museum of Art Bridgestone Open Firestone and Ford tire controversy Firestone Country Club International Labor Rights Forum v Firestone Tire and Rubber Co The
Voice of Firestone WGC - Bridgestone Invitational Automotive industry in the United States Automotive industry Economy of the United States Transportation in
the United States American vehicle manufacturers ( list ) AGCO Challenger Tractor Massey Ferguson AM General American Expedition Vehicles American Growler Amp
Electric Vehicles Anteros Coachworks Arcimoto Armour Group , Inc .
</item 4>

<item 5>
Firestone Tire and Rubber Company
Harvey Firestone had a friendship with Henry Ford . Firestone used this relationship to become the original equipment supplier of Ford Motor Company automobiles
, and was also active in the replacement market . In 1988 , the company was sold to the Japanese Bridgestone Corporation . Contents ( hide ) 1 History 1.1 Early
- to - mid-20th century 1.2 Restructuring and sale to Bridgestone 2 In motorsport 3 Corporate troubles 3.1 Great American streetcar scandal 3.2 Firestone 500
tread separation problem 3.3 Liberian rubber plantation 3.4 Ford Explorer rollover problem 4 Television advertisement jingle 5 Other brands 6 See also 7
References 8 External links History ( edit ) Early - to - mid-20th century ( edit ) The First Firestone store Firestone newspaper ad from 1919 , explaining the
benefits of their cord tire . Firestone was originally based in Akron , Ohio , also the hometown of its archrival , Goodyear Tire and Rubber Company , and
another two mid-sized competitors , General Tire and Rubber and BF Goodrich .
</item 5>

<item 6>
Firestone Tire and Rubber Company
The combined Bridgestone / Firestone North American operations are now based in Nashville , Tennessee . In 2008 , the companies celebrated a 20 - year
anniversary of the merger , and changed the tire division name to Bridgestone Americas Tire Operations , LLC . In 2012 , Bridgestone Americas opened a $100
million technical center in Akron . Firestone tires used for the Indianapolis 500 race . Apart from tires , several companies and divisions operate with the
Firestone brand in its name . These companies include Firestone Building Products , LLC , Firestone Industrial Products , LLC , Firestone Complete Auto Care ,
Firestone Natural Rubber Company and Firestone Specialty Products . Firestone Building Products and Firestone Industrial Products are headquartered in
Indianapolis , Indiana and operate in 23 U.S. states and ten countries , with 11,000 employees worldwide . The company reports annual sales of more than $2.5
billion . In 1972 , Firestone received a ten - year import `` concession '' by the Kenyan government to secure Firestone 's investment in a domestic tire plant
, which gave it a virtual monopoly . This included both general price and foreign exchange controls .
</item 6>

<item 7>
Firestone Tire and Rubber Company
ISBN 978 - 0 - 15 - 692620 - 1 . Jump up ^ `` A Global Dream '' . Bridgestone Americas . Retrieved 3 August 2013 . Jump up ^ `` History of Bridgestone /
Firestone '' . Bridgestone / Firestone Canada . 2009 . Archived from the original on 10 May 2010 . Jump up ^ Firestone 8000 Tire Order by Ford Ford Chooses
Firestone for Model T Jump up ^ Canada manufactures first Firestone tire Archived 2010 - 05 - 10 at the Wayback Machine . Firestone Canada Incorporated Jump up
^ Chris Nichols ( 2013 - 03 - 01 ) . `` DispL. A. Case # 52 : L.A. 's First Firestone Tire - Los Angeles Magazine '' . Lamag.com . Retrieved 2015 - 12 - 17 .
Jump up ^ Lost Memphis Firestone Tire & Rubber Company Jump up ^ Firestone Closings Jump up ^ Peck , Merton J.
</item 7>

<item 8>
Firestone Tire and Rubber Company
The manufacturer returned in 1995 to the CART series with technical assistance from Bridgestone . Goodyear retired after 1999 , thereby leaving Firestone as the
single supplier of the IndyCar Series as of 2017 . Corporate troubles ( edit ) A service manager explains periodic recommended engine part replacements . Great
American streetcar scandal ( edit ) In 1950 , Firestone along with General Motors and Standard Oil were charged and convicted of criminal conspiracy for their
part in the Great American streetcar scandal . The scandal included purchasing streetcar systems throughout the United States and dismantling and replacing them
with buses . Firestone 500 tread separation problem ( edit ) Radial tires were introduced to the U.S. market by rivals Goodrich and Michelin in the late 1960s ,
and Firestone lacked their own radial tire . The first radial tire developed and produced by Firestone was the ill - fated Firestone 500 Radial . Manufacturing
of the new tire was performed on equipment designed to manufacture bias - ply tires . During the 1970s , Firestone experienced major problems with the Firestone
500 radial .
</item 8>

<item 9>
Firestone Tire and Rubber Company
www.propublica.org . Pro Publica . Jump up ^ `` Frequently Asked Questions '' . firestonenaturalrubber.com . Firestone Natural Rubber . Jump up ^ Fienstein A (
2011 ) The shadow world : Inside the global arms trade . New York , USA : Farrar , Straus and Giroux Jump up ^ `` Investing in Liberia '' .
firestonenaturalrubber.com . Firestone Natural Rubber . Jump up ^ `` Firestone Claim '' . socialfunds.com . Jump up ^ Miller , T. Christian . `` Firestone and
the Warlord '' . www.propublica.org . ProPublica . Jump up ^ `` Firestone and the Warlord '' . www.pbs.org . PBS Frontline . Jump up ^ `` Statement of Joan
Claybrook On Firestone Tire Defect and Ford Explorer Rollovers Before the Transportation Subcommittee United States Senate Committee on Appropriations '' .
Public Citizen. 2000 - 09 - 06 . Retrieved 2007 - 03 - 21 .
</item 9>

<item 10>
Firestone Tire and Rubber Company
East Los Angeles College has proposed a new satellite campus at the site . In 1928 the company built a factory in Brentford , England , a longtime Art Deco
landmark on a major route into the city . This closed in 1979 . In 1936 the company opened a plant in Memphis , Tennessee . With a work force exceeding 3,000
employees , the Memphis plant was the largest tire manufacturer in the company 's worldwide operation . On July 1 , 1963 , the company celebrated the production
of 100 million tires in Memphis . The plant was closed in 1982 . During World War II the company was called on by the U.S. Government to make artillery shells ,
aluminum kegs for food transport and rubberized military products . Firestone ranked 55th among United States corporations in the value of World War II military
production contracts . In the 1940s , Firestone was given a defense contract to produce plastic helmet liners . While outproduced by Westinghouse Electric they
still made a fair amount for the M1 Helmet .
</item 10>

<item 11>
Firestone Tire and Rubber Company
A service representative in Berkeley Heights , New Jersey . In late 1979 , Firestone brought in John Nevin , the ex-head of Zenith Electronics , as president to
save the hemorrhaging company from total collapse . It was more than a billion dollars in debt at the time , and losing 250 million dollars a year . Nevin
closed nine of the company 's seventeen manufacturing plants , including six in one day . He relocated the company from its ancestral home in Akron to Chicago .
He spun off non-tire related businesses , including the Firestone Country Club . It was considered a deliberate plan to boost the stock price , and it paid off
. In 1988 , after discussions with Pirelli , Nevin negotiated the sale of the company to the Japanese company Bridgestone . Bridgestone Corporation Japan was
able to buy the company for much less than it had been worth a decade and a half earlier . The combined Bridgestone / Firestone North American operations are
now based in Nashville , Tennessee .
</item 11>

<item 12>
Firestone Tire and Rubber Company
Television advertisement jingle ( edit ) Early Firestone Advertisement Where the Rubber Meets the Road is an advertisement jingle that was frequently used in
the 1960s and 1970s , especially on televised sporting events . The jingle was sung by Don Rondo . Wherever wheels are rolling , No matter what the load , The
name that 's known is Firestone Where the rubber meets the road Other brands ( edit ) Bridgestone / Firestone also produces tires under the Fuzion brand name .
Fuzion is a tire manufactured in China for Bridgestone / Firestone as a budget replacement tire . Makes include the Fuzion UHP Sport A / S , SUV , and Touring .
See also ( edit ) Bridgestone Firestone - Apsley Rubber Company Formula One tires Tom Gegax IndyCar Series References ( edit ) Jump up ^ Newton , James ( June
1989 ) . Uncommon Friends : Life with Thomas Edison , Henry Ford , Harvey Firestone , Alexis Carrel , and Charles Lindbergh . Mariner Books . ISBN 978 - 0 - 15
- 692620 - 1 .
</item 12>

<item 13>
Firestone Tire and Rubber Company
Jump up ^ `` History '' . Jags.org . Retrieved 2015 - 12 - 17 . Jump up ^ `` Forewarnings of Fatal Flaws '' . Time . 1979 - 06 - 25 . Retrieved 2007 - 03 - 22 .
Jump up ^ `` Timeline of key events in the history of Ford and Firestone '' . St. Petersburg Times . Retrieved 2007 - 03 - 22 . ^ Jump up to : `` Firestone 's
Second Big Tire Blowout '' . Wharton School of University of Pennsylvania . 2000 - 08 - 30 . Retrieved 2007 - 03 - 22 . Jump up ^ Donald N. Sull ( 2000 - 11 -
27 ) . `` The Dynamics of Standing Still : Firestone Tire & Rubber and the Radial Revolution '' . Harvard Business School . Retrieved 2007 - 03 - 22 . Jump up ^
`` Joint Committees Deliver Opening Statements at Congressional Hearing on Firestone Recall '' . CNN . 2000 - 09 - 06 .
</item 13>

<item 14>
Firestone Tire and Rubber Company
Retrieved 2007 - 03 - 21 . Jump up ^ Isidore , Chris ( May 21 , 2001 ) . `` Firestone severs ties to Ford '' . CNN . Jump up ^ NHTSA Recall Campaign 01T - 016
Q4 Vehicle Safety Recall Quarterly Report Information , January 25 , 2008 ( Amended March 26 , 2009 ) ( from the National Highway Traffic Safety Administration
) ^ Jump up to : Channel 2 Investigation Finds Recalled Tires for Sale , November 4 , 2013 Archived November 5 , 2013 , at the Wayback Machine . Jump up ^ ``
Firestone Jingle '' ( QuickTime ) . Firestone . Retrieved 2007 - 03 - 22 . External links ( edit ) Wikimedia Commons has media related to Firestone Tire and
Rubber Company .
</item 14>

<item 15>
Firestone Tire and Rubber Company
Firestone tire and Rubber company - wikipedia Firestone tire and Rubber company Jump to : navigation , search Firestone Tire and Rubber Company Type Subsidiary
Industry Manufacturing Founded Akron , Ohio , United States ( August 3 , 1900 ; 117 years ago ( 1900 - 08 - 03 ) ) Founder Harvey Firestone Headquarters 200 4th
Ave S , Nashville , Tennessee , United States Area served Worldwide Key people Gordon Knapp ( CEO and President ) Bill Thompson ( COO ) Products Tires Revenue
US $ 2.09 billion ( 2004 ) Number of employees 40,000 Parent Bridgestone ( 1988 -- present ) Website firestone.com The Firestone Tire and Rubber Company is an
American tire company founded by Harvey Samuel Firestone in 1900 to supply pneumatic tires for wagons , buggies , and other forms of wheeled transportation
common in the era . Firestone soon saw the huge potential for marketing tires for automobiles . The company was a pioneer in the mass production of tires .
Harvey Firestone had a friendship with Henry Ford .
</item 15>

<item 16>
Firestone Tire and Rubber Company
Founded on August 3 , 1900 , the company initiated operations with 12 employees . Together , Firestone and Goodyear were the largest suppliers of automotive
tires in North America for over 75 years . In 1906 Henry Ford chose Firestone for Model T original equipment tires . In 1918 , Firestone Tire and Rubber Company
of Canada was incorporated in Hamilton , Ontario and in 1922 , the first Canadian - made tire rolled off the line on September 15 . During the 1920s , Firestone
produced the Oldfield tire , named for racing driver Barney Oldfield . In 1926 , the company opened one of the world 's biggest rubber plantations in Liberia ,
West Africa , spanning more than 1 million acres . 1926 was also the year that the company opened its first Firestone Complete Auto Care store ( Firestone
Complete Auto Care is a division of Firestone that offers automotive maintenance and repair ) . In 1927 , Henry Ford and tire maven Harvey Firestone took a trip
to Los Angeles to select locations for their new factories .
</item 16>

<item 17>
Firestone Tire and Rubber Company
Willys Marathon Motor Works Marmon Roosevelt Marvel Motors Matbro Mercer Monaco Coach Muntz Car Company Oliver Farm Equipment Packard Peerless Motor Company
Pierce - Arrow Sebring Vanguard Sterling Trucks Studebaker Erskine Rockne Stutz Twentieth Century Motor Car Corporation United Defense VL White Wildfire Defunct
factories Brampton Assembly ( AMC ) Diamond - Star Motors Fiat Chrysler factories closed Ford factories closed General Motors factories closed NUMMI Packard
Automotive Plant Volkswagen Westmoreland Assembly Related topics AAA Chicago Auto Show Interstate Highway System National Highway Traffic Safety Administration
New York International Auto Show North American International Auto Show SAE International ( 1 ) Although New Flyer is Canadian , their Subsidiaries , NABI and
Motor Coach Industries , are headquartered in the U.S. ( 2 ) Former meaning the company is no longer in the automotive manufacturing business Portal Retrieved
from `` https://en.wikipedia.org/w/index.php?title=Firestone_Tire_and_Rubber_Company&oldid=806664689 '' Categories : 1900 establishments in Ohio American
companies established in 1900 Tire manufacturers Automotive companies of the United States Companies based in Akron , Ohio Manufacturing companies based in
Nashville , Tennessee Bridgestone U.S.
</item 17>

<item 18>
Firestone Tire and Rubber Company
Friends say Ford wanted to be near the ocean and picked Long Beach and suggested Firestone go to South Gate , California . The tiny community southeast of
Downtown was mostly agriculture at the time and Firestone found 40 acres of beanfield to house his new manufacturing plant . Architects Curlett and Beelman
created a spectacular four - storey Italianate complex , with its own power plant and gorgeous polychrome murals by Gladding McBean depicting the tire and
rubber - making process . A year after the plant opened in 1928 it doubled in size . By 1954 , when they added the Corporal guided missile to their offerings ,
the plant was nearly a million square feet . The town grew around Firestone , they named the main boulevard through town after Harvey , and Los Angeles became
the number one tire market in the country . By the mid-1970s Ford and GM had massive layoffs as Firestone and other manufacturers opened new plants in non-union
locales like Wilson , North Carolina . After much downsizing the end came in 1980 when 1,300 workers were laid off and the plant closed .
</item 18>

<item 19>
Firestone Tire and Rubber Company
The lack of trust stemmed from concerns that Ford had not heeded warnings by Bridgestone / Firestone relating to the design of the Ford Explorer . In 2006 ,
Firestone announced renewed efforts to recall tires of the same model recalled in 2000 after the tires were linked to recent deaths and injuries . According to
Firestone 's last filing with the National Highway Transportation Administration , only 90,259 of more than 2.5 million recalled tires were confirmed as removed
from service . In November 2013 , two recalled Wilderness AT tires were found in Atlanta , Georgia . One of the tires was offered for sale as new at a used tire
retail shop . Some outside observers have speculated about the blame worthiness of both parties . Firestone 's tires being prone to tread separation and failure
, and the SUVs being especially prone to rolling over if a tire fails at speed compared to other vehicles . A subsequent NHTSA investigation of real world
accident data showed that the Ford Explorer SUVs in question were no more likely to roll over than any other SUV , after a tread separation .
</item 19>

<item 20>
Firestone Tire and Rubber Company
Corporal Missile In 1951 , Firestone was given the defense contract for the MGM - 5 Corporal missile . Firestone was given a total of US $ 6,888,796 for the
first 200 Missiles . This missile was known as the `` Embryo of the Army '' and was a surface - to - surface guided missile which could deliver a high -
explosive warhead up to 75 nautical miles ( 139 km ) . It was later modified to be able to carry a nuclear payload for use in the event of Cold War hostilities
in Eastern Europe . This missile was replaced in 1962 by the MGM - 29 Sergeant system . In 1961 , Firestone acquired the Dayton Tire division from the Dayco
Corporation . Restructuring and sale to Bridgestone ( edit ) Firestone Firehawk 700 195 / 55 R 15 ( 2017 ) Firestone operates a chain of repair shops which
perform maintenance on cars . A service representative in Berkeley Heights , New Jersey .
</item 20>
=== END ITEM id=96a5c4bc00134297 ===

=== ITEM id=0dd9ee5585a658d7 ===
Gold sentences and facts:
Sentence 0: And There's More is a comedy sketch show starring Jimmy Cricket produced by Central Independent Television for ITV from 1985 till 1988.
  Fact 0.0: And There's More is a comedy sketch show.
  Fact 0.1: And There's More stars Jimmy Cricket.
  Fact 0.2: And There's More was produced by Central Independent Television.
  Fact 0.3: And There's More was produced for ITV.
  Fact 0.4: And There's More was produced from 1985 till 1988.
Sentence 1:  He currently lives with his family in Rochdale, North West England.
  Fact 1.0: The person described in this passage currently lives with his family in Rochdale, North West England.
  Fact 1.1: The person described in this passage currently lives in Rochdale.
  Fact 1.2: Rochdale is in North West England.

Retrieved items:
<item 1>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 1>

<item 2>
John Garabedian
John H. Garabedian is an American radio personality and disc jockey born on December 20, 1941 (age 75).

 He is best known as the creator and former long-time host of "Open House Party".

 He has been involved in Massachusetts radio and television stations for over fifty years.

 Garabedian currently owns three homes, all in New England: one in Southborough, Massachusetts, another on Cape Cod, and a cabin-like home in Cabot, Vermont.
</item 2>

<item 3>
Hotel Kenmore Hall
Hotel Kenmore Hall is a 22-story single room occupancy hotel located at 145 East 23rd Street in the Gramercy section of Manhattan, designed by architect Maurice
Deutsch and constructed in 1927.

 Author Nathanael West lived and worked at the hotel as a night manager in the early years after the hotel opened; one of West's real-life experiences at the
hotel inspired the incident between Romola Martin and Homer Simpson that would later appear in "The Day of the Locust" (1939).

 West allowed friends like Edmund Wilson, Erskine Caldwell, S. J. Perelman and Maxwell Bodenheim free room and meals.

 Dashiell Hammett finished "The Maltese Falcon" here
</item 3>

<item 4>
John Steiner
John Steiner (born 7 January 1941 in Chester, Cheshire) is an English actor.

 Tall, thin and gaunt, Steiner attended the Royal Academy of Dramatic Arts and worked for a few years at the BBC.

 Steiner featured in a lead role in a television production of "Design for Living" by Noël Coward.

 Later he found further work primarily in films including "Marat/Sade" (1967), and the original "Bedazzled" (1967) with Peter Cook and Dudley Moore.

 In 1969, Steiner was hired to play a part in the spaghetti western "Tepepa", and also appeared opposite Franco Nero in "White Fang", directed by Lucio Fulci.
</item 4>

<item 5>
Jeff Ragsdale
Jeffrey Charles "Jeff" Ragsdale ( ) is an American author, documentary filmmaker, actor and stand-up comedian.

 In 2011 he posted a flyer in New York City as a "social experiment", stating his phone number and asking people to call him, describing himself as "Jeff, one
lonely guy".

 He was overwhelmed with thousands of calls after photos of the flyer were posted on the internet.

 The experience led to his 2012 book "Jeff, One Lonely Guy", and indirectly to a 2013 pilot episode for a reality television show, "Being Noticed", and a
starring role in the 2014 documentary "Hotline".
</item 5>

<item 6>
Rubin Schron
Other buildings he owns include the Monterey, a 521-unit rental multifamily building on Manhattan's Upper East Side; over the decades, Schron has also amassed a
portfolio of Mitchell-Lama apartment buildings whose values have been skyrocketing to record values, after reverting to market rates when government subsidies
expired.

 In 2007, he sold nearly 4,000 units of former Mitchell-Lama properties in five complexes in Harlem and on Roosevelt Island for $940 million.

 Schron, who practices Orthodox Judaism, has eight children and 50 grandchildren.

 He and his family have lived in the same single-family home in Brooklyn for many decades.
</item 6>

<item 7>
Elizabeth Austin (writer)
Elizabeth Austin (born 1958) is an American writer living in Oak Park, Illinois.

 Austin has lived in the Midwestern United States all her life.

 She began her journalism career at the now-defunct City News Bureau of Chicago and has written articles for national news magazines such as "Newsweek" and
"Time", in addition to a wide range of other national and regional publications, such as "People", and the "Chicago Tribune".

 She has also written for "The Washington Monthly, Ladies Home Journal, Good Housekeeping, Self", and "Shape".

 She has often written about medicine and health care.

 Austin also has been heard on WBEZ, the National Public Radio station in Chicago, as well as the BBC in the UK and Scotland.

 She has appeared on the Today Show and on ITV in Europe.
</item 7>

<item 8>
KKBN
KKBN (93.5 FM) The Cabin a radio station since 1986 broadcasting a Country music format since March 2000.

 Licensed to Twain Harte, California, United States, the station serves the greater Mother Lode area comprising Tuolumne and Calaveras Counties with a combined
population of approximately 110,000.

 The station is currently owned by Clarke Broadcasting Corporation.
</item 8>

<item 9>
Mayor of the Sunset Strip
Mayor of the Sunset Strip is a 2003 documentary film on the life of Rodney Bingenheimer directed by George Hickenlooper, and produced by Chris Carter.

 In 2011, Craig Hlavaty of the "Houston Press" named "Mayor of the Sunset Strip" at number eight on the paper's list of "The 31 Best Music Documentaries of All
Time".

 The film won the Best Documentary Feature at the 2004 Santa Barbara International Film Festival.
</item 9>

<item 10>
And There's More
And There's More is a comedy sketch show starring Jimmy Cricket produced by Central Independent Television for ITV from 1985 till 1988.
</item 10>

<item 11>
Tiffany Theater
The Tiffany Theater was the first theater located on the Sunset Strip in West Hollywood, California.

 Located just west of La Cienega, it stood between the Playboy Club and Dino’s Lodge restaurant.

 Before being converted from the Mary Webb Davis Modeling School office at 8532 W. Sunset Blvd to a movie theater, the building had been seen in the 1958-1964
television series "77 Sunset Strip" as the office for detectives Efrem Zimbalist, Jr.

, Roger Smith, and Edd Byrnes.
</item 11>

<item 12>
Rebecca Forstadt
Rebecca Lynn Forstadt (born December 16, 1953), also known as Reba West, is an American voice actress, best known for playing young female roles in various
animated series.

 After studying theater at Orange Coast College, in Costa Mesa, California, Forstadt began her acting career by working at Knott's Berry Farm's Bird Cage
Theater, performing melodramas, often as the damsel in distress character.

 Later, she went to Hollywood where she worked as a wardrobe mistress on such television shows as "The White Shadow" and "Hill Street Blues", as well as for the
film "S.O.B.".

 She also spent several years doing live theater in the Los Angeles area.

 Most notably, she won some recognition for her portrayal of the character Josette in the world premiere of Eugène Ionesco's "Tales for People Under 3 Years of
Age" at the Stages Theatre Center in 1982.

 She starred in several low-budget movies such as "Mugsy's Girls", with Ruth Gordon and Laura Branigan, and "Round Numbers" with Kate Mulgrew, Samantha Eggar,
and Shani Wallis.
</item 12>

<item 13>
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
</item 13>

<item 14>
Zachary Throne
As a singer, Zachary has sung on many TV and radio jingles.

 He provided the singing voice for the character, "Mark Winkle" on the television series, "California Dreams" as well as the singing voice for the character,
"Greg Brady" in the films, "The Brady Bunch Movie" and "A Very Brady Sequel".

 Currently, he resides in Las Vegas, Nevada where he performs in many shows.

 From 2012-2014, he was the lead singer/lead guitar player/bass player for the Sin City Sinners, a group that also featured former Faster Pussycat guitarist and
co-founder Brent Muscat as well as Slash bass player, Todd Kerns.

 .

 With the group, he recorded two albums, "DIVEBAR Days Revisited" and "A Sinners Christmas 2", both released in 2013.
</item 14>

<item 15>
Amy O'Neill
Amy O'Neill (born July 8, 1971) is an American performer and former actress.

 After appearing in several sitcoms and starring as Molly Stark on "The Young and the Restless" in 1986, she was cast in her notable role as Amy Szalinski in
the 1989 Disney film, "Honey, I Shrunk the Kids", for which she was nominated for a Young Artist Award.

 She reprised her role as Amy Szalinski in the 1992 sequel, "Honey, I Blew Up the Kid" and appeared as Lisa Barnes in "Where's Rodney?

".
</item 15>

<item 16>
Bob Thomas (actor)
Bob Thomas (born March 1, 1954 in Appalachia, Virginia ) is a radio personality, actor, and writer.

 He was one of the top radio announcers in Knoxville, Tennessee for 25 years.

 As an actor, he has appeared in many films and hundreds of commercials.

 He wrote two episodes of the popular TV show "Lizzie McGuire".

 In 2004, his voice was heard as "Slammin' Sammy" in the film "Friday Night Lights".
</item 16>

<item 17>
Standard Star Building
The Standard Star Building is a historic commercial structure located in the Downtown section of New Rochelle, Westchester County, New York.

 The building, designed by architect Lawrence J. Barnard, was completed in 1924 and is an architecturally significant example of the Italian Renaissance style
in New Rochelle.

 Although it has been altered, these changes occurred only on the Le Count Place façade and the interior of the building.

 The original Standard Star building exterior remains largely unchanged.

 It is further historically significant for its association with a long-published New Rochelle newspaper covering life in New Rochelle.
</item 17>

<item 18>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 18>

<item 19>
Live in Old Smokey
Live in Old Smokey is a live CD by English singer/songwriter Linda Lewis recorded at Ronnie Scott's in London and issued in 2006.
</item 19>

<item 20>
Terry Ray (actor)
Terry Ray (born February 12, 1961) is an American actor, screenwriter, and producer.

 Some of his work includes "Gaydar" and "Cost of Living" (2009).

 Ray is the creator and writer of "here!

 TV"'s sitcom "From Here on OUT", the first original gay sitcom created by a gay network.

 Terry stars in the sitcom, along with Juliet Mills, Suzanne Whang and T.J. Hoban.

<br><br>Terry Ray's 1987 appearance on Scrabble (game show) is noted as number 3 in the "10 Great Gay Moments in Game Show History", after Charles Nelson Reilly
and Paul Lynde.

 In the same appearance, Terry was also named as one of the "5 Weirdest Game Show Contestants Ever", by Movieline.

<br><br>Terry’s first professional writing job was the stage performance “Hollywood Goes Classical" at the venerable Dorothy Chandler Pavilion starring Mickey
Rooney, Michael York, Dean Jones, Rhonda Fleming and several other classic film stars.
</item 20>
=== END ITEM id=0dd9ee5585a658d7 ===

=== ITEM id=64a3eb610097d871 ===
Gold sentences and facts:
Sentence 0: This article covers the professional life of George W. Bush , the 43rd President of the United States . Prior to his election as President in 2000 , Bush held numerous other positions , including being an oil executive , an owner of the Texas Rangers baseball team , and Governor of Texas . ( Also see Governorship of George W. Bush . )
  Fact 0.0: This article covers the professional life of George W. Bush.
  Fact 0.1: George W. Bush was the 43rd President of the United States.
  Fact 0.2: Bush was elected President in 2000.
  Fact 0.3: Before his election as President, Bush held numerous other positions.
  Fact 0.4: Bush was an oil executive.
  Fact 0.5: Bush was an owner of the Texas Rangers baseball team.
  Fact 0.6: Bush was Governor of Texas.
  Fact 0.7: The article Governorship of George W. Bush is a see-also reference.

Retrieved items:
<item 1>
Professional life of George W. Bush
Against the advice of his counsel , Bush repaid the loan by selling $848,000 worth of stock in Harken Energy . Harken reported significant financial losses
within a year of this sale , triggering allegations of insider trading . On March 27 , 1992 , the Securities and Exchange Commission concluded that Bush had a
`` preexisting plan '' to sell , that Bush had a `` relatively limited role in Harken management '' , and that it had not seen evidence of insider trading . The
subsequent SEC investigation ended in 1992 with a memo stating `` it appears that Bush did not engage in illegal insider trading , '' but noted that the memo ``
must in no way be construed as indicating that the party has been exonerated or that no action may ultimately result '' . Critics allege that this decision was
strongly influenced by the makeup of the SEC at the time , which heavily favored Bush . The chairman at the time was Richard Breeden , a good friend of the Bush
family 's who had been nominated to the SEC by President George H.W. Bush and who had been a lawyer in James Baker 's firm , Baker Botts .
</item 1>

<item 2>
2005 World Series
In one of those ways that patterns appear to emerge in sporting events , the White Sox World Series win in 2005 , along with the Boston Red Sox win in 2004 ,
symmetrically bookended the two teams ' previous World Series winners and the long gaps between , with the Red Sox and White Sox last Series wins having come in
1918 and 1917 , respectively . Series statistics ( edit ) Victorious White Sox players being honored at the White House by President George W. Bush . Chicago
skyline during the World Series supporting the White Sox AL Chicago White Sox ( 4 ) vs. NL Houston Astros ( 0 ) Game Date Score Location Time Attendance October
22 Houston Astros -- 3 , Chicago White Sox -- 5 U.S. Cellular Field 3 : 13 41,206 October 23 Houston Astros -- 6 , Chicago White Sox -- 7 U.S.
</item 2>

<item 3>
Houston’s professional baseball team was the minor-league Buffaloes from 1888 to 1961. George Kirksey, Craig Cullinan, oilman R.E. “Bob” Smith, and former mayor
and judge Roy Hofheinz formed the Houston Sports Association to secure a major-league team. After MLB resisted expansion, they helped launch the rival
Continental League, prompting the established leagues to expand. The Continental League folded in 1960; on October 17, the National League awarded Houston
</item 3>

<item 4>
Houston Astros
Louis Browns ( 1902 -- 1953 ) Washington Senators I ( 1901 -- 1960 ) Washington Senators II ( 1961 -- 1971 ) Championship play List of champions Championship
Series Division Series Wild Card winners Related articles Designated hitter Professional baseball National League Organization Parent league : Major League
Baseball Partner league : American League Honorary president : Bill Giles Current teams East Atlanta Braves Miami Marlins New York Mets Philadelphia Phillies
Washington Nationals Central Chicago Cubs Cincinnati Reds Milwaukee Brewers Pittsburgh Pirates St. Louis Cardinals West Arizona Diamondbacks Colorado Rockies
Los Angeles Dodgers San Diego Padres San Francisco Giants Former , relocated , and disestablished teams 19th - century National League teams Boston Beaneaters /
Braves ( 1883 -- 1952 ) Milwaukee Braves ( 1953 -- 1965 ) Brooklyn Dodgers ( 1883 -- 1957 ) New York Giants ( 1883 -- 1957 ) Houston Colt .
</item 4>

<item 5>
2017 World Series
Hinch Bench Coach 26 Alex Cora First Base Coach 48 Rich Dauer Third Base Coach 8 Gary Pettis Pitching Coach 56 Brent Strom Hitting Coach 39 Dave Hudgens
Assistant Hitting Coach 55 Alonzo Powell Bullpen Coach 52 Craig Bjornson Bullpen Catcher 85 Javier Bracamonte Bullpen Catcher 96 Carlos Muñoz Regular season
American League Division Series American League Championship Series Houston Astros Formerly the Houston Colt . 45s Based in Houston , Texas Franchise Expansion
Draft History Seasons Records No - hitters Awards Players Managers Owners and executives First - round draft picks Opening Day starting pitchers All articles
Ballparks Colt Stadium Houston Astrodome Minute Maid Park Spring training : Geronimo Park Cocoa Expo Stadium Osceola County Stadium The Ballpark of the Palm
Beaches Lore 1980 NL West tie - breaker game Killer B 's 2015 AL Wild Card Game Houston Strong Culture AstroTurf Orbit Crawford Boxes Tal 's Hill Continental
League Houston Buffs Houston College Classic Ball Four ( Jim Bouton book ) The Bad News Bears in Breaking Training Murder at the World Series Night Game `` The
Hot Tub '' ( Seinfeld episode ) Boyhood `` Holy Toledo ! ''
</item 5>

<item 6>
2005 World Series
2016 2017 2018 Houston Astros Formerly the Houston Colt . 45s Based in Houston , Texas Franchise Expansion Draft History Seasons Records No - hitters Awards
Players Managers Owners and executives First - round draft picks Opening Day starting pitchers All articles Ballparks Colt Stadium Houston Astrodome Minute Maid
Park Spring training : Geronimo Park Cocoa Expo Stadium Osceola County Stadium The Ballpark of the Palm Beaches Lore 1980 NL West tie - breaker game Killer B 's
2015 AL Wild Card Game Houston Strong Culture AstroTurf Orbit Crawford Boxes Tal 's Hill Continental League Houston Buffs Houston College Classic Ball Four (
Jim Bouton book ) The Bad News Bears in Breaking Training Murder at the World Series Night Game `` The Hot Tub '' ( Seinfeld episode ) Boyhood `` Holy Toledo !
'' Sunshine Kids Darryl Kile Award Key personnel Owner : Jim Crane President : Reid Ryan General Manager : Jeff Luhnow Manager : A.J.
</item 6>

<item 7>
Professional life of George W. Bush
Jump up ^ `` CNN.com - White House defends Bush handling of stock sale - July 3 , 2002 '' . Jump up ^ `` Files : Bush Knew Firm 's Plight Before Stock Sale '' .
Washington Post . 2002 - 07 - 21 . Retrieved 2007 - 01 - 02 . Jump up ^ http://www.austinchronicle.com/issues/vol17/issue19/pols.bush.html Jump up ^ `` Team
Player - Texas - Joe Nick Patoski '' . Jump up ^ `` ESPN.com - Major League Baseball - Friday : Bush gets to know Texas '' . Jump up ^ `` Bush Was n't Always a
Front - Runner '' . Washington Post . 1999 - 10 - 17 . Retrieved 2007 - 04 - 07 .
</item 7>

<item 8>
The Houston Astros, founded as the Colt .45s in 1962, are based in Houston, Texas, and have played in both the National and American Leagues. Their ballparks
include Colt Stadium, the Astrodome, and Minute Maid Park. Through 2017, they had a 4,391–4,552–5 regular-season record and a 35–45 playoff record. Key figures
listed include owner Jim Crane, president Reid Ryan, general manager Jeff Luh
</item 8>

<item 9>
Houston Astros
45s Based in Houston , Texas Franchise Expansion Draft History Seasons Records No - hitters Awards Players Managers Owners and executives First - round draft
picks Opening Day starting pitchers All articles Ballparks Colt Stadium Houston Astrodome Minute Maid Park Spring training : Geronimo Park Cocoa Expo Stadium
Osceola County Stadium The Ballpark of the Palm Beaches Lore 1980 NL West tie - breaker game Killer B 's 2015 AL Wild Card Game Houston Strong Culture AstroTurf
Orbit Crawford Boxes Tal 's Hill Continental League Houston Buffs Houston College Classic Ball Four ( Jim Bouton book ) The Bad News Bears in Breaking Training
Murder at the World Series Night Game `` The Hot Tub '' ( Seinfeld episode ) Boyhood `` Holy Toledo ! '' Sunshine Kids Darryl Kile Award Key personnel Owner :
Jim Crane President : Reid Ryan General Manager : Jeff Luhnow Manager : A.J.
</item 9>

<item 10>
George W. Bush founded oil firm Arbusto Energy in 1979, sold it to Spectrum 7 in 1984, and joined Harken Energy after its 1986 merger. In 1989, he invested
about $606,000 for a 2% stake in the Texas Rangers; the franchise’s 1998 sale earned him $14.9 million. His 1990 Harken stock sale, shortly before major losses
were reported, prompted insider-trading allegations.
</item 10>

<item 11>
Houston Astros
Faced with declining attendance at the Astrodome and the inability of management to obtain a new stadium , in the 1991 off - season Astros management announced
its intention to sell the team and move the franchise to the Washington , D.C. area . However , the move was not approved by other National League owners , thus
compelling the Astros to remain in Houston . Shortly thereafter , McMullen ( who also owned the NHL 's New Jersey Devils ) sold the team to Texas businessman
Drayton McLane in 1993 , who committed to keeping the team in Houston . Shortly after McLane 's arrival , which coincided with the maturation of Bagwell and
Biggio , the Astros began to show signs of consistent success . After finishing second in their division in 1994 ( in a strike year ) , 1995 , and 1996 , the
Astros won consecutive division titles in 1997 , 1998 , and 1999 . In the 1998 season , the Astros set a team record with 102 victories .
</item 11>

<item 12>
Professional life of George W. Bush
Bush and who had been a lawyer in James Baker 's firm , Baker Botts . The SEC 's general counsel at the time was James Doty , who had been appointed by
President H.W. Bush and as a lawyer in James Baker 's firm , Baker Botts had represented George W. Bush when arrangements were made to acquire the Texas Rangers
baseball franchise ( although Doty recused himself from the investigation . ) . With Baker Botts representing W. Bush , the Saudi BinLaden family and W. Bush 's
funding conduit James R. Bath , Doty was involved in the frivilous litigation campaign launched in the attempt to intimidate BinLaden middleman James R Bath 's
business partner ( ( Charles W. ( `` Bill '' ) White ) ) into cooperating with the attempted cover - up of secret BinLaden Family funding of W. Bush 's
campaigns and businesses . Bush 's own lawyer was Robert Jordan , who had been `` partners with both Doty and Breeden at Baker Botts and who later became George
W. Bush 's ambassador to Saudi Arabia '' .
</item 12>

<item 13>
2005 World Series
Cup Chronicle - Telegraph Cup Book : World Series Category : World Series Chicago White Sox Based in Chicago , Illinois Franchise History Seasons Owners and
executives Managers Players Opening Day starting pitchers first - round draft picks Broadcasters Team records Award winners No - hitters Ballparks South Side
Park Comiskey Park Guaranteed Rate Field Spring training : * Recreation Park Palm Springs Stadium Plant Field Al Lopez Field Payne Park Ed Smith Stadium Tucson
Electric Park Camelback Ranch Culture and lore 1994 bat burglary 2008 Blackout Game Andy the Clown Armour Square / Bridgeport Black Sox Scandal Curse of the
Black Sox Eight Men Out Field of Dreams Shoeless Joe ( novel ) Captain Stubby and the Buccaneers Disco Demolition Night `` Do n't Stop Believin ' '' Gene Honda
The Hitless Wonders `` Let 's Go ,
</item 13>

<item 14>
Professional life of George W. Bush
Professional life of George W. Bush - wikipedia Professional life of George W. Bush Jump to : navigation , search George W. Bush This article covers the
professional life of George W. Bush , the 43rd President of the United States . Prior to his election as President in 2000 , Bush held numerous other positions
, including being an oil executive , an owner of the Texas Rangers baseball team , and Governor of Texas . ( Also see Governorship of George W. Bush . )
Contents ( hide ) 1 Business 1.1 Texas Rangers and allegations of insider trading 1.2 Early political career 2 See also 3 References Business ( edit ) Bush
began his industry career in 1979 , when he established Arbusto Energy , an oil and gas exploration company he financed with his education trust fund surplus
and money from other investors , including Dorothy Bush , Lewis Lehrman , William Henry Draper III , Bill Gammell , and James R. Bath , the last of whom
represented Salem bin Laden , a half - brother and cousin of Osama bin Laden .
</item 14>

<item 15>
Professional life of George W. Bush
In 1984 , Bush sold the company , hurt in the wake of the 1979 energy crisis , to Spectrum 7 , another Texas gas exploration firm . Under the terms of the sale
, Bush became CEO . Spectrum 7 lost revenue and was merged into Harken Energy Corporation in 1986 , with Bush becoming a director of Harken . Texas Rangers and
allegations of insider trading ( edit ) After working on his father 's successful 1988 presidential campaign , Bush learned from fellow Yale alumnus William
DeWitt , Jr. , that family friend Eddie Chiles wanted to sell the Texas Rangers baseball franchise along with the new sports stadium ; built on land acquired
under eminent domain law and built under funding financed through taxpayers ' funds backed by a bond issued for its debt . In April 1989 , Bush assembled a
group of investors from his father 's close friends , including fellow fraternity brother Roland W. Betts ; the group bought an 86 % share of the Rangers for
$75 million . Bush received a 2 % share by investing $606,302 , of which $500,000 was a bank loan .
</item 15>

<item 16>
Professional life of George W. Bush
attorneys controversy Email controversy Judicial appointments Supreme Court controversies Cabinet Pardons Impeachment efforts Life Presidential library Early
life Military service controversy ( Killian documents controversy and authenticity issues ) Professional life Governorship of Texas Prairie Chapel Ranch Bush
compound Clinton Bush Haiti Fund Speeches Axis of evil Mission Accomplished State of the Union address 2002 2003 2005 2006 2007 2008 Elections United States
House of Representatives elections , 1978 Texas gubernatorial election 1994 1998 Presidential campaign 2000 Republican Party presidential primaries , 2000
Republican National Convention 2000 United States presidential election , 2000 Bush v. Gore United States presidential election , 2004 Public image Bushisms
Nicknames As the subject of books and films Fictionalized portrayals Miss Me Yet ? Books A Charge to Keep ( 1999 ) Decision Points ( 2010 ) 41 : A Portrait of
My Father ( 2014 ) Portraits of Courage ( 2017 ) Family Laura Bush ( wife ) Barbara Pierce Bush ( daughter ) Jenna Bush Hager ( daughter ) George H.W.
</item 16>

<item 17>
Houston Astros
In November 2010 , Drayton McLane announced that the Astros were being put up for sale . McLane stated that because the Astros were one of the few franchises in
Major League Baseball with only one family as the owners , he was planning his estate . McLane was 75 years old as of November 2011 . In March 2011 , local
Houston businessman Jim Crane emerged as the front - runner to purchase the franchise . In the 1980s , Crane founded an air freight business which later merged
with CEVA Logistics , and later founded Crane Capital Group . McLane and Crane had a previous handshake agreement for the franchise in 2008 , but Crane abruptly
changed his mind and broke off discussions . Crane also attempted to buy the Chicago Cubs in 2008 and the Texas Rangers during their 2010 bankruptcy auction .
Crane came under scrutiny because of previous allegations of discriminatory hiring practices regarding women and minorities , among other issues . This delayed
MLB 's approval process . During the summer of 2011 , a frustrated Crane hinted that the delays might threaten the deal .
</item 17>

<item 18>
Professional life of George W. Bush
Securities and Exchange Commission ( SEC ) ruled that it would not charge Bush with insider trading . On June 22 , Bush sold his 212,140 shares of stock anyway
for a net profit of $848,560 . The very next quarter , Harken announced losses of $23 million , which continued to the end of the year when the stock ``
plummeted from $4 to $1.25 '' . As President , Bush has refused to authorize the SEC to release its full report on the Harken investigation . When the Rangers
franchise was sold for $250 million in 1998 , at a total profit of $170 million , Bush personally received $14.9 million for his $600,000 investment . As
managing general partner of the Rangers , Bush assisted the team 's media relations and the construction of a new stadium . Many in Arlington protested that the
stadium was paid for with public funds , and when the stadium title was given to the Texas Rangers Organization , it effectively allowed Bush to cash out public
funds . His public role generated valuable goodwill and reinforced name recognition throughout Texas .
</item 18>

<item 19>
Houston Astros
1 Out of circulation , but not retired 3 Hall of Fame 3.1 Baseball Hall of Fame members 3.2 Ford C. Frick Award recipients 3.3 Texas Sports Hall of Fame 4
Current roster 5 Minor league affiliations 6 Radio and television 7 Mascots 8 References 9 External links Franchise history ( edit ) Major League Baseball comes
to Texas ( edit ) See also : Houston Buffaloes From 1888 until 1961 , Houston 's professional baseball club was the minor league Houston Buffaloes . Although
expansion from the National League eventually brought an MLB team to Texas in 1962 , Houston officials had been making efforts to do so for years prior . There
were four men chiefly responsible for bringing Major League Baseball to Houston : George Kirksey and Craig Cullinan , who had led a futile attempt to purchase
the St. Louis Cardinals in 1952 ; R.E. `` Bob '' Smith , a prominent oilman and real estate magnate in Houston who was brought in for his financial resources ;
and Judge Roy Hofheinz , a former Mayor of Houston and Harris County Judge who was recruited for his salesmanship and political style .
</item 19>

<item 20>
Professional life of George W. Bush
In House of Bush , House of Saud , Craig Unger notes that at the time of Bush 's sale , Harken Energy `` was expected to run out of money in just three days ''
( p. 123 ) . In a last - ditch attempt to save the company , Harken was advised by the endowment fund of Harvard University to spin off two of its lower -
performing divisions . `` According to a Harken memo , if the plan did not go through , the company had ' no other source of immediate financing . ' '' Bush had
already taken out a $500,000 loan and sought Harken 's general counsel for advice . The reply was explicit : `` The act of trading , particularly if close in
time to the receipt of the inside information , is strong evidence that the insider 's investment decision was based on the inside information ... the insider
should be advised not to sell '' . This memo was turned over by Bush 's attorney the day after the U.S. Securities and Exchange Commission ( SEC ) ruled that it
would not charge Bush with insider trading .
</item 20>
=== END ITEM id=64a3eb610097d871 ===
