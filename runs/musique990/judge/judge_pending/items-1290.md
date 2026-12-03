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

=== ITEM id=c544f8fc939cf6cb ===
Gold sentences and facts:
Sentence 0: Before its current usage, alma mater was an honorific title for various Latin mother goddesses, especially Ceres or Cybele, and later in Catholicism for the Virgin Mary. It entered academic usage when the University of Bologna adopted the motto Alma Mater Studiorum ("nurturing mother of studies"), which describes its heritage as the oldest operating university in the Western world. It is related to alumnus, a term used for a university graduate that literally means a "nursling" or "one who is nourished".
  Fact 0.0: Before its current usage, alma mater was an honorific title for various Latin mother goddesses, especially Ceres or Cybele.
  Fact 0.1: Alma mater was later an honorific title in Catholicism for the Virgin Mary.
  Fact 0.2: Alma mater entered academic usage when the University of Bologna adopted the motto Alma Mater Studiorum ('nurturing mother of studies').
  Fact 0.3: The motto Alma Mater Studiorum describes the University of Bologna's heritage as the oldest operating university in the Western world.
  Fact 0.4: Alma mater is related to alumnus, a term used for a university graduate.
  Fact 0.5: Alumnus literally means a 'nursling' or 'one who is nourished'.
Sentence 1: The Alma Mater is a bronze statue by sculptor Lorado Taft, a beloved symbol of the University of Illinois at Urbana-Champaign. The 10,000-pound statue depicts a mother-figure wearing academic robes and flanked by two attendant figures representing "Learning" and "Labor", after the University's motto "Learning and Labor." Sited at the corner of Green and Wright Streets at the heart of the campus, the statue is an iconic figure for the university and a popular backdrop for student graduation photos. It is appreciated for its romantic, heraldic overtones and warmth of pose. The statue was removed from its site at the entrance to the university for restoration in 2012 and was returned to its site in the spring of 2014.
  Fact 1.0: The Alma Mater is a bronze statue by sculptor Lorado Taft.
  Fact 1.1: The Alma Mater statue is a beloved symbol of the University of Illinois at Urbana-Champaign.
  Fact 1.2: The Alma Mater statue weighs 10,000 pounds.
  Fact 1.3: The Alma Mater statue depicts a mother-figure wearing academic robes.
  Fact 1.4: The Alma Mater statue is flanked by two attendant figures representing 'Learning' and 'Labor'.
  Fact 1.5: The two attendant figures are named after the University's motto 'Learning and Labor.'
  Fact 1.6: The Alma Mater statue is sited at the corner of Green and Wright Streets at the heart of the campus.
  Fact 1.7: The Alma Mater statue is an iconic figure for the university and a popular backdrop for student graduation photos.
  Fact 1.8: The Alma Mater statue is appreciated for its romantic, heraldic overtones and warmth of pose.
  Fact 1.9: The Alma Mater statue was removed from its site at the entrance to the university for restoration in 2012.
  Fact 1.10: The Alma Mater statue was returned to its site in the spring of 2014.
Sentence 2: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 2.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 2.1: The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 2.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 2.3: The settlement's first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 2.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 2.5: Settlers from Kentucky, Virginia, and as far as North Carolina came to the city.
  Fact 2.6: By 1832, Senator Calhoun had fallen out of favor with the public.
  Fact 2.7: By 1832, the town renamed itself Springfield after Springfield, Massachusetts.
  Fact 2.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley, known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 2.9: Springfield, Massachusetts had built itself up from frontier outpost to national power through ingenuity.
  Fact 2.10: The newly named Springfield, Illinois sought to emulate Springfield, Massachusetts.
  Fact 2.11: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 2.12: Kaskaskia continued as capital through statehood in 1818 and through the first year as a state in 1819.
  Fact 2.13: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 2.14: Springfield became the third and current capital of Illinois in 1839.
  Fact 2.15: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 2.16: Abraham Lincoln and his associates were nicknamed the 'Long Nine.'
  Fact 2.17: The Long Nine had a combined height of 54 feet (16 m).
Sentence 3: Taito A. Kantonen (24 April 1900 in Karstula, Finland – 26 April 1993 in Springfield, Ohio, United States) was a theologian. At the age of 3 he moved to the United States, where he later attended Harvard University and received a degree in theology. He wrote many books including "Man in the Eyes of God".
  Fact 3.0: Taito A. Kantonen was born on 24 April 1900 in Karstula, Finland.
  Fact 3.1: Taito A. Kantonen died on 26 April 1993 in Springfield, Ohio, United States.
  Fact 3.2: Taito A. Kantonen was a theologian.
  Fact 3.3: Taito A. Kantonen moved to the United States at the age of 3.
  Fact 3.4: Taito A. Kantonen later attended Harvard University in the United States and received a degree in theology.
  Fact 3.5: Taito A. Kantonen wrote many books including 'Man in the Eyes of God.'

Retrieved items:
<item 1>
List of capitals in the United States
Washington, D.C. is the current federal capital city of the United States, as it has been since 1800. Each U.S. state has its own capital city, as do many of
its Insular areas. Historically, most states have not changed their capital city since becoming a state, but the capital cities of their respective preceding
colonies, territories, kingdoms, and republics typically changed multiple times. There have also been other governments within the current borders of the United
States with their own capitals, such as the Republic of Texas, Native American nations, and other unrecognized governments.
</item 1>

<item 2>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 2>

<item 3>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 3>

<item 4>
History of Georgia (U.S. state)
Georgia has had five different capitals in its history. The first was Savannah, the seat of government during British colonial rule, followed by Augusta,
Louisville, Milledgeville, and Atlanta, the capital city from 1868 to the present day. The state legislature has gathered for official meetings in other places,
most often in Macon and especially during the American Civil War.
</item 4>

<item 5>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 5>

<item 6>
Taito Kantonen
Taito A. Kantonen (24 April 1900 in Karstula, Finland – 26 April 1993 in Springfield, Ohio, United States) was a theologian. At the age of 3 he moved to the
United States, where he later attended Harvard University and received a degree in theology. He wrote many books including "Man in the Eyes of God".
</item 6>

<item 7>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 7>

<item 8>
Alma Mater (Illinois sculpture)
The Alma Mater is a bronze statue by sculptor Lorado Taft, a beloved symbol of the University of Illinois at Urbana-Champaign. The 10,000-pound statue depicts a
mother-figure wearing academic robes and flanked by two attendant figures representing "Learning" and "Labor", after the University's motto "Learning and
Labor." Sited at the corner of Green and Wright Streets at the heart of the campus, the statue is an iconic figure for the university and a popular backdrop for
student graduation photos. It is appreciated for its romantic, heraldic overtones and warmth of pose. The statue was removed from its site at the entrance to
the university for restoration in 2012 and was returned to its site in the spring of 2014.
</item 8>

<item 9>
Alma mater
Before its current usage, alma mater was an honorific title for various Latin mother goddesses, especially Ceres or Cybele, and later in Catholicism for the
Virgin Mary. It entered academic usage when the University of Bologna adopted the motto Alma Mater Studiorum ("nurturing mother of studies"), which describes
its heritage as the oldest operating university in the Western world. It is related to alumnus, a term used for a university graduate that literally means a
"nursling" or "one who is nourished".
</item 9>

<item 10>
Capital punishment in the United States
Puerto Rico's constitution expressly forbids capital punishment, stating "The death penalty shall not exist", setting it apart from all U.S. states and
territories other than Michigan, which also has a constitutional prohibition (eleven other states and the District of Columbia have abolished capital punishment
through statutory law). However, capital punishment is still applicable to offenses committed in Puerto Rico, if they fall under the jurisdiction of the federal
government, though federal death penalty prosecutions there have generated significant controversy.
</item 10>
=== END ITEM id=c544f8fc939cf6cb ===

=== ITEM id=d1463952132d92d9 ===
Gold sentences and facts:
Sentence 0: On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
  Fact 0.0: Bank of America announced on January 11, 2008 that it planned to purchase Countrywide Financial for $4.1 billion in stock.
  Fact 0.1: Bank of America Corporation announced on June 5, 2008 that it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation.
  Fact 0.2: On June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders for the planned merger with Bank of America.
  Fact 0.3: Bank of America Corporation completed its purchase of Countrywide Financial Corporation on July 1, 2008.
  Fact 0.4: In 1997, Countrywide spun off Countrywide Mortgage Investment as an independent company called IndyMac Bank.
  Fact 0.5: Federal regulators seized IndyMac on July 11, 2008.
  Fact 0.6: The IndyMac seizure followed a week-long bank run.
Sentence 1: Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214 cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major cities.
  Fact 1.0: Boston is an intellectual, technological, and political center.
  Fact 1.1: Boston has lost some important regional institutions.
  Fact 1.2: Boston lost the acquisition of The Boston Globe by The New York Times.
  Fact 1.3: Boston lost local financial institutions to mergers and acquisitions, including FleetBoston Financial.
  Fact 1.4: FleetBoston Financial was acquired by Charlotte-based Bank of America in 2004.
  Fact 1.5: Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati-based Macy's.
  Fact 1.6: Boston has experienced gentrification in the latter half of the 20th century.
  Fact 1.7: Housing prices in Boston have increased sharply since the 1990s.
  Fact 1.8: Living expenses in Boston have risen.
  Fact 1.9: Boston has one of the highest costs of living in the United States.
  Fact 1.10: Boston was ranked the 129th most expensive major city in the world in a 2011 survey of 214 cities.
  Fact 1.11: Despite cost of living issues, Boston ranks high on livability ratings.
  Fact 1.12: Boston ranked 36th worldwide in quality of living in 2011 in a survey of 221 major cities.

Retrieved items:
<item 1>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 1>

<item 2>
Webex
Subrah Iyar, and Min Zhu founded WebEx in 1995. Neel Kamal co-created the video conference call software under the name VideoTouch, which was later renamed to
WebEx. (The WebEx name was origninally trademarked by Mark Eppley of Traveling Software for an offline browser software product originally developed and named
by a company called "Milktruck". Zhu had co-founded Future Labs (one of the first companies to produce multi-point document-collaboration software) in 1991. Zhu
met Iyar, then a vice-president and general manager of Quarterdeck, when Quarterdeck acquired Future Labs in 1996. Iyar became president of Future Labs, which
had become a Quarterdeck subsidiary, and the same year Iyar and Zhu went on to co-found WebEx. On March 15, 2007, Cisco Systems announced it would acquire WebEx
for $3.2 billion.
</item 2>

<item 3>
Bank of America Home Loans
Bank of America Home Loans is the mortgage unit of Bank of America. In 2008, Bank of America purchased the failing Countrywide Financial for $4.1 billion. In
2006, Countrywide financed 20% of all mortgages in the United States, at a value of about 3.5% of United States GDP, a proportion greater than any other single
mortgage lender.
</item 3>

<item 4>
Tanzania
Countrywide, sued by California Attorney General Jerry Brown for "unfair business practices" and "false advertising" was making high cost mortgages "to
homeowners with weak credit, adjustable rate mortgages (ARMs) that allowed homeowners to make interest-only payments". When housing prices decreased, homeowners
in ARMs then had little incentive to pay their monthly payments, since their home equity had disappeared. This caused Countrywide's financial condition to
deteriorate, ultimately resulting in a decision by the Office of Thrift Supervision to seize the lender.
</item 4>

<item 5>
Royal Dutch Shell
In November 2004, following a period of turmoil caused by the revelation that Shell had been overstating its oil reserves, it was announced that the Shell Group
would move to a single capital structure, creating a new parent company to be named Royal Dutch Shell plc, with its primary listing on the London Stock
Exchange, a secondary listing on the Amsterdam Stock Exchange, its headquarters and tax residency in The Hague, Netherlands and its registered office in London.
The unification was completed on 20 July 2005 and the original owners delisted their companies from the respective exchanges. On 20 July 2005, the Shell
Transport & Trading Company plc was delisted from the LSE, where as, Royal Dutch Petroleum Company from NYSE on 18 November 2005. The shares of the company were
issued at a 60/40 advantage for the shareholders of Royal Dutch in line with the original ownership of the Shell Group.
</item 5>

<item 6>
Goodrich Corporation
The Goodrich Corporation, formerly the B.F. Goodrich Company, was an American aerospace manufacturing company based in Charlotte, North Carolina. Founded in
Akron, Ohio in 1870 as Goodrich, Tew & Co. by Dr. Benjamin Franklin Goodrich. The company name was changed to the ``B.F. Goodrich Company ''in 1880, to
BFGoodrich in the 1980s, and to`` Goodrich Corporation'' in 2001.
</item 6>

<item 7>
Litton Industries
Litton Industries was a large defense contractor in the United States named after inventor Charles Litton, Sr., bought by the Northrop Grumman Corporation in
2001.
</item 7>

<item 8>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 8>

<item 9>
CJCW
CJCW is a Canadian radio station broadcasting at 590 AM in Sussex, New Brunswick. The station plays an adult contemporary format and is owned & operated by the
Maritime Broadcasting System. The station has been on the air since June 1975.
</item 9>

<item 10>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Manchester, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 10>

<item 11>
Ken Hachikian
He received his BA in Economics and MBA from Harvard University. As a financial and operating executive, he worked for 9 years with The Boston Consulting Group,
advising Fortune 1000 companies on corporate, financial and operational strategies. From 1991 to 1994, Hachikian served as President of LINC Scientific Leasing,
Inc., and, from 1983 to 1989, as President and CEO of Wellesley Medical Management, Inc. He is the Board Chairman of the Cambridge Heart, Inc.
</item 11>

<item 12>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 12>

<item 13>
RBC Bank
RBC Bank is the trading name of RBC Bank (Georgia), N.A., the United States-based retail banking division of the Royal Bank of Canada (RBC) which is targeted
toward Canadian snowbirds, expatriates, and frequent tourists.
</item 13>

<item 14>
Banknotes of the pound sterling
In 2012 Northern Bank adopted the name of its Copenhagen - based parent company Danske Bank Group and rebranded its retail banking operation. In June 2013 the
bank issued a new series of £10 and £20 notes bearing the new brand name; at the same time it also announced that it would cease production of £50 and £100
notes. Older notes bearing the Northern Bank name will continue in circulation for some time as they are gradually withdrawn, and remain acceptable forms of
payment. In spite of the Danish name on the new notes, banknotes issued by Danske Bank are sterling notes and should not be confused with banknotes of the
Danish krone issued by the Danmarks Nationalbank, Denmark's central bank.
</item 14>

<item 15>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 15>

<item 16>
Life, Love & Hope
Life, Love & Hope is the sixth studio album by American rock band Boston. It was released on December 3, 2013 by Frontiers Records, making it their first studio
album in eleven years. It is the first album released following the death of Brad Delp. Delp recorded vocals on the songs "Didn't Mean to Fall in Love", "Sail
Away", "Someone", and "Te Quiero Mia", the last of which being a re-arrangement of "I Had a Good Time", from "Corporate America".
</item 16>

<item 17>
Boston
Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe
by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by
Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston
has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and
Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214
cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major
cities.
</item 17>

<item 18>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 18>

<item 19>
John W. Henry
John William Henry II (born September 13, 1949) is an American businessman and investor and the founder of John W. Henry & Company, an investment management
firm. He is the principal owner of The Boston Globe, the Boston Red Sox and Liverpool Football Club and co-owner of Roush Fenway Racing. In March 2006, Boston
Magazine estimated Henry's net worth at $1.1 billion but noted that his company had recently experienced difficulties. In November 2012, the company announced
that it would stop managing clients' money by the end of the year, and Henry confirmed that total assets under the firm's management had fallen from $2.5
billion in 2006 to less than $100 million as of late 2012. As of July 2017, Forbes estimated his net worth to be $2.6 billion.
</item 19>

<item 20>
The Ritz-Carlton Hotel Company
Blackstone Real Estate Acquisitions of New York bought The Ritz - Carlton Boston at auction for $75 million in February 1998. A month later, Marriott
International of Bethesda, Maryland, acquired the hotel from Blackstone for $100 million. Marriott, which franchises and manages Marriott's 325,000 rooms, then
bought The Ritz - Carlton Hotel Co. and rights to The Ritz - Carlton name worldwide from W.B. Johnson for $290 million in a two - part transaction completed in
1998.
</item 20>

<item 21>
Cargo 360
On July 30, 2007 Oak Hill Capital Partners acquired Southern Air and merged the two airlines into one, giving birth to Southern Air Holdings, Inc. Consequently,
Cargo 360 was absorbed into Southern Air in January 2008 and ceased operating under its own colors.
</item 21>

<item 22>
Sky UK
The service started on 1 September 1993 based on the idea from the then chief executive officer, Sam Chisholm and Rupert Murdoch, of converting the company
business strategy to an entirely fee-based concept. The new package included four channels formerly available free-to-air, broadcasting on Astra's satellites,
as well as introducing new channels. The service continued until the closure of BSkyB's analogue service on 27 September 2001, due to the launch and expansion
of the Sky Digital platform. Some of the channels did broadcast either in the clear or soft encrypted (whereby a Videocrypt decoder was required to decode,
without a subscription card) prior to their addition to the Sky Multichannels package. Within two months of the launch, BSkyB gained 400,000 new subscribers,
with the majority taking at least one premium channel as well, which helped BSkyB reach 3.5 million households by mid-1994. Michael Grade criticized the
operations in front of the Select Committee on National Heritage, mainly for the lack of original programming on many of the new channels.
</item 22>

<item 23>
Second Bank of the United States
The Second Bank of the United States, located in Philadelphia, Pennsylvania, was the second federally authorized Hamiltonian national bank in the United States
during its 20-year charter from February 1816 to January 1836. The bank's formal name, according to section 9 of its charter as passed by Congress, was "The
President, Directors, and Company, of the Bank of the United States."
</item 23>

<item 24>
Bank of England
In 1998, it became an independent public organisation, wholly owned by the Treasury Solicitor on behalf of the government, with independence in setting monetary
policy.
</item 24>

<item 25>
Brunswick Boat Group
The Brunswick Boat Group, headquartered in Knoxville, Tennessee, United States, is the largest maker of pleasure boats in the world. The company's net sales
were US$1.7 billion in 2008, and US$1.0 billion in 2012. The Boat Group makes Sea Ray, Bayliner and Meridian pleasure boats; Boston Whaler offshore fishing
boats; and Crestliner, Cypress Cay, Harris (formerly FloteBote), Lowe, Lund, Princecraft fishing, deck and pontoon boats. Brunswick is one of the largest boat
makers by units in Europe, with Quicksilver, Uttern and Valiant boat brands. In New Zealand, Brunswick also owns the Rayglass boat brand. Brunswick markets its
specialty boats through Brunswick Commercial and Government Products. Attwood and Kellogg boat parts and accessories, once a part of the group, are now a part
of the Mercury Marine group.
</item 25>

<item 26>
Standard Insurance Company
Standard Insurance Company, also branded as The Standard, is an American insurance and financial company which is a subsidiary of StanCorp Financial Group,
headquartered in Portland, Oregon. On July 23, 2015, Meiji Yasuda, a Japanese mutual insurance group, made an offer to purchase Stancorp Financial for $5
billion. The transaction was completed in the first quarter of 2016.
</item 26>

<item 27>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Farnham, Surrey, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 27>

<item 28>
Boston
The Embargo Act of 1807, adopted during the Napoleonic Wars, and the War of 1812 significantly curtailed Boston's harbor activity. Although foreign trade
returned after these hostilities, Boston's merchants had found alternatives for their capital investments in the interim. Manufacturing became an important
component of the city's economy, and by the mid-19th century, the city's industrial manufacturing overtook international trade in economic importance. Until the
early 20th century, Boston remained one of the nation's largest manufacturing centers and was notable for its garment production and leather-goods industries. A
network of small rivers bordering the city and connecting it to the surrounding region facilitated shipment of goods and led to a proliferation of mills and
factories. Later, a dense network of railroads furthered the region's industry and commerce.
</item 28>

<item 29>
Hale & Kilburn
The Hale & Kilburn company of Philadelphia was a furniture manufacturing company founded by Henry S. Hale and Cheney Kilburn. The Hale & Kilburn company's
primary business was the production of railroad car seats for the greatly expanding American railroad companies. The Hale & Kilburn company was sold to J.P.
Morgan & Co. in 1911 for $9 million.
</item 29>

<item 30>
Brian Moynihan
Brian Thomas Moynihan (born October 19, 1959) is an American lawyer, businessman and the chairman and CEO of Bank of America. He joined the board of directors,
following his promotion to president and CEO in 2010.
</item 30>

<item 31>
Dominion Enterprises
Dominion Enterprises is a Norfolk, Virginia-based media and information services company for the automotive, real estate, and travel industries. It has Internet
and printed media operations. Dominion Enterprises was established in September 2006 by Landmark Media Enterprises (formerly Landmark Communications), following
a division of assets of its predecessor company, Trader Publishing, between shared owners Landmark and Cox Enterprises. In September 2017, Dominion Enterprises
sold ForRent.com to CoStar Group for $350 million in cash and $35 million worth of stock. In May 2017, Dominion Domains, division of Dominion Enterprises,
launched new website servicing the domain name industry.
</item 31>

<item 32>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 32>

<item 33>
Paul Saleh
Paul N. Saleh (born 1957), is an American business executive who served as the Chief Financial Officer (CFO) and Executive Vice President for Nextel
Communications. He later served as interim chief executive officer (CEO) of Sprint Nextel Corporation in late 2007 and as the company's CFO from 2001 to 2008.
In November, 2010 Mr. Saleh was named Gannett's Chief Financial Officer. In May, 2012 Mr. Saleh was named CSC's Chief Financial Officer and currently holds this
position.
</item 33>

<item 34>
Tanzania
IndyMac reported that during April 2008, Moody's and Standard & Poor's downgraded the ratings on a significant number of Mortgage-backed security (MBS) bonds
including $160 million of those issued by IndyMac and which the bank retained in its MBS portfolio. IndyMac concluded that these downgrades would have
negatively impacted the Company's risk-based capital ratio as of June 30, 2008. Had these lowered ratings been in effect at March 31, 2008, IndyMac concluded
that the bank's capital ratio would have been 9.27% total risk-based. IndyMac warned that if its regulators found its capital position to have fallen below
"well capitalized" (minimum 10% risk-based capital ratio) to "adequately capitalized" (8–10% risk-based capital ratio) the bank might no longer be able to use
brokered deposits as a source of funds.
</item 34>

<item 35>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 35>

<item 36>
Cinematronics
About 1987, Cinematronics was acquired by Tradewest and renamed the Leland Corporation and continued to make arcade and PC game software. Tradewest was bought
out by WMS in 1994 to become their console division.
</item 36>

<item 37>
North British and Mercantile Insurance
The North British and Mercantile Insurance Company was a British-based company founded in 1809 in Edinburgh and absorbed as a subsidiary of the Commercial Union
in 1959. The company was also known as the North British Insurance Company, North British Fire Office and North British Fire Insurance Company.
</item 37>

<item 38>
History of the Puritans in North America
Other Puritans were convinced that New England could provide a religious refuge, and the enterprise was reorganized as the Massachusetts Bay Company. In March
1629, it succeeded in obtaining from King Charles a royal charter for the establishment of the Massachusetts Bay Colony. In 1630, the first ships of the Great
Puritan Migration sailed to the New World, led by John Winthrop.
</item 38>

<item 39>
Cyprus Popular Bank
She tendered her resignation due to disagreements, with the Governor of the Central Bank of Cyprus and the Central Bank Board members, who amended the lawyers
of the legacy entity, without consulting her. Veteran banker Chris Pavlou who is an expert in Treasury and risk management took over as Special Administrator of
the legacy entity in April 2015 until December 2016. The legacy entity is pursuing legal action against former major shareholder Marfin Investment Group.
</item 39>

<item 40>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 40>

<item 41>
Fisher Brothers
Fisher Brothers is a real estate firm in New York City. It was formed by Martin Fisher in 1915, soon joined by his brothers Larry (born 1907), and Zachary (born
1910). The Fisher family has substantial real estate holdings in New York City and elsewhere and are considered one of the "royal families" of New York real
estate, alongside such clans as the Dursts, Roses, Rudins, and Tishmans. The family's fortune was estimated at $800 million in 1988.
</item 41>

<item 42>
Area codes 978 and 351
Area code 978 was created as a split from area code 508 on September 1, 1997 and covers north central and most of northeastern Massachusetts (LATA code 128).
Use of 978 became mandatory February 1, 1998. Prior to when this area was served by 508 (July 1988), it was served only by the 617 area code, along with the
rest of the eastern two - thirds of the state. 351 has been sharing the service area since May 2, 2001. Since then, 10 digit local dialing is mandatory.
</item 42>

<item 43>
RBC Bank
On June 19, 2011, PNC Financial Services agreed to buy RBC Bank USA from Royal Bank of Canada for $3.45 billion. The sale of RBC Bank closed in March 2012. Upon
acquisition, all RBC Bank branches were rebranded as PNC branches and the RBC Bank brand became dormant for US customers.
</item 43>

<item 44>
David A. Galloway
David A. Galloway (born 1943), a Canadian, was the CEO of Torstar and was chairman of the board of Bank of Montreal from 2004 to 2012, which is also known as
BMO Financial Group.
</item 44>

<item 45>
Cyprus Popular Bank
Cyprus Popular Bank (from 2006 to 2011 known as Marfin Popular Bank) was the second largest banking group in Cyprus behind the Bank of Cyprus until it was
'shuttered' in March 2013 and split into two parts. The 'good' Cypriot part was merged into the Bank of Cyprus (including insured deposits under 100,000 Euro)
and the 'bad' part or legacy entity holds all the overseas operations as well as uninsured deposits above 100,000 Euro, old shares and bonds. The uninsured
depositors were subject to a bail-in and became the new shareholders of the legacy entity. As at May 2017, the legacy entity is one of the largest shareholders
of Bank of Cyprus with 4.8% but does not hold a board seat. All the overseas operations, of the now defunct Cyprus Popular Bank, are also held by the legacy
entity, until they are sold by the Special Administrator, at first Ms Andri Antoniadou, who ran the legacy entity for two years, from March 2013 until 3 March
2015.
</item 45>

<item 46>
Warm Ways
"Warm Ways" is a song performed by British/American music group Fleetwood Mac. The song was written and performed by group keyboardist/vocalist Christine McVie.
In October 1975, "Warm Ways" was released as the lead single from the album entitled "Fleetwood Mac" in the United Kingdom. It was not released as a single in
the United States, where "Over My Head" was issued as the first single instead.
</item 46>

<item 47>
Boston
Boston has been a noted religious center from its earliest days. The Roman Catholic Archdiocese of Boston serves nearly 300 parishes and is based in the
Cathedral of the Holy Cross (1875) in the South End, while the Episcopal Diocese of Massachusetts, with the Cathedral Church of St. Paul (1819) as its episcopal
seat, serves just under 200 congregations. Unitarian Universalism has its headquarters on Beacon Hill. The Christian Scientists are headquartered in Back Bay at
the Mother Church (1894). The oldest church in Boston is First Church in Boston, founded in 1630. King's Chapel, the city's first Anglican church, was founded
in 1686 and converted to Unitarianism in 1785. Other churches include Christ Church (better known as Old North Church, 1723), the oldest church building in the
city, Trinity Church (1733), Park Street Church (1809), Old South Church (1874), Jubilee Christian Church and Basilica and Shrine of Our Lady of Perpetual Help
on Mission Hill (1878).
</item 47>

<item 48>
Harley-Davidson
In 1981, AMF sold the company to a group of 13 investors led by Vaughn Beals and Willie G. Davidson for $80 million. Inventory was strictly controlled using the
just - in - time system.
</item 48>

<item 49>
Abraham & Straus
BULLET::::- 1900's - Federated Department Stores, Inc. was formed in 1900 as a holding company by several family-owned department stores, including Abraham &
Straus, F&R Lazarus & Co. (along with its Cincinnati-based subsidiary, Shillito's), and Filene's of Boston. Corporate offices established in Columbus, Ohio,
later moved to Cincinnati. In 1992, Federated Department Stores merges with Allied Stores Corporation. The A&S and Jordan Marsh divisions were consolidated,
forming the A&S/Jordan Marsh division, headquartered in Brooklyn, NY. Early in the new year, Macy's files for bankruptcy protection under Chapter 11. In 1994
the Federated Department Stores acquired the now bankrupt R.H. Macy & Company and combines Macy's, headquartered in New York City, with A&S/Jordan Marsh. In
1995, the name Abraham & Straus is dropped in favor of the more widely known name Macy's, and Macy's East is formed. Other A&S locations were converted to
Stern's.
</item 49>

<item 50>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 50>
=== END ITEM id=d1463952132d92d9 ===
