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

=== ITEM id=c6871e91ff11006d ===
Gold sentences and facts:
Sentence 0: Pramod Bhasin stepped down as President and CEO of Genpact, India's largest business process outsourcing (BPO) company, becoming non-executive Vice Chairman in 2011.
  Fact 0.0: Pramod Bhasin stepped down as President of Genpact.
  Fact 0.1: Pramod Bhasin stepped down as CEO of Genpact.
  Fact 0.2: Genpact is India's largest business process outsourcing (BPO) company.
  Fact 0.3: Pramod Bhasin became non-executive Vice Chairman in 2011.
Sentence 1: Genpact is a global business process management and services and IT corporation with key offices in New York City, United States.
  Fact 1.0: Genpact is a global business process management and services corporation.
  Fact 1.1: Genpact is an IT corporation.
  Fact 1.2: Genpact has key offices in New York City, United States.

Retrieved items:
<item 1>
Simtek
Simtek (Simulation Technology) was an engineering consultancy firm and Formula One racing team.

 The Formula One (F1) engineering consultancy arm, Simtek Research, was founded in 1989 by Max Mosley and Nick Wirth.

 It originally was involved in many areas of Formula One, including wind tunnel construction and chassis building for third parties.

 Simtek Grand Prix, the racing team, launched in 1993 and competed in the 1994 and 1995 seasons achieving a best result of ninth place.

 With large debts and a lack of sponsorship money, Simtek went into voluntary liquidation in June 1995.
</item 1>

<item 2>
Mike Long (American businessman)
and returning it to profitability.

 Touching on his experience of bringing about the initial public offerings of web-based businesses, Long would say that investors needed to be presented "with
an entirely new face every few months," and that "the only way to run one of these Silicon Valley companies was to forget everything you'd learned outside of
Silicon Valley."
</item 2>

<item 3>
Genpact
Genpact is a global business process management and services and IT corporation with key offices in New York City, United States.

 It’s listed on the New York Stock Exchange under the symbol G.In 2016, the company reported net revenues of US$2.57 billion with more than 77,000 employees in
20 countries.

 Genpact provides consulting services to hundreds of clients, including approximately one-fifth of the Fortune Global 500.
</item 3>

<item 4>
Dun &amp; Bradstreet
Dun & Bradstreet, Inc. () is a company that provides commercial data, analytics and insights for business, headquartered in Short Hills, a community in
Millburn, New Jersey, US.

 It offers a wide range of products, and services for risk and finance, operations and supply, and sales and marketing professionals, as well as research and
insights on global business issues, serving customers in government and industries such as communications, technology, strategic financial services, and
retail/telecommunications/manufacturing markets.

 Often referred to as D&B, the company’s database contains more than 265 million business records worldwide.
</item 4>

<item 5>
Prem Ganapathy
Prem Ganapathy is an Indian entrepreneur and businessman.

 He is the founder of the restaurant chain Dosa plaza.

 Starting with meager investment, he expanded Dosa plaza into a restaurant chain with 45 outlets in India, New Zealand, Oman, and UAE.
</item 5>

<item 6>
Bombardier Inc.
Bombardier Inc. (] ) is a multinational aerospace and transportation company based in Montreal, Quebec, Canada.

 Starting as a maker of snow machines or snowmobiles, over the years it has grown into a large manufacturer of regional airliners, business jets, mass
transportation equipment, and recreational equipment, and a provider of financial services.
</item 6>

<item 7>
Blue Origin
Blue Origin is an American privately funded aerospace manufacturer and spaceflight services company set up by Amazon.com founder Jeff Bezos with its
headquarters in Kent, Washington.

 The company is developing technologies to enable private human access to space with the goal to dramatically lower costs and increase reliability.

 Blue Origin is employing an incremental approach from suborbital to orbital flight, with each developmental step building on its prior work.

 The company motto is ""Gradatim Ferociter"", Latin for "Step by Step, Ferociously".

 Blue Origin is developing a variety of technologies, with a focus on rocket-powered Vertical Takeoff and Vertical Landing (VTVL) vehicles for access to
suborbital and orbital space.

 The company's name refers to the blue planet, Earth, as the point of origin.
</item 7>

<item 8>
Richard Yoo
Richard Yoo is an American entrepreneur, the co-founder and former CEO of the web hosting company Rackspace, and the founder and former CEO of web hosting
company ServerBeach.
</item 8>

<item 9>
Suresh Kashinath Haware
Suresh Haware or Suresh Kashinath Haware is a member of the Bharatiya Janata Party (BJP) from the Belapur constituency.

 He was a nuclear scientist till he became a politician.

 Suresh Haware is also the managing director of Haware Engineers & Builders Pvt. Ltd. and he has always dreamt of building good homes for the residents of Navi
Mumbai.

 Suresh Haware and the company Haware Engineers & Builders Pvt. Ltd. have been credit to be the pioneers of "affordable housing" in India.

 Having won many prestigious awards like Glory of India award from Institute of Economic Studies (IES) and Artists in Concrete Award, Haware Builders is one of
the most trusted names in the real estate market in Mumbai, Navi Mumbai & Thane, with their latest project being Haware Citi at Ghodbunder Road in Thane.

 Suresh Haware has stood in the 2009 elections from Belapur constituency.
</item 9>

<item 10>
Joseph Saunders
Joseph W. Saunders (born c. 1945) is the executive chairman and former CEO of the multibillion-dollar global payments technology company Visa Inc., appointed in
2007.

 Before joining Visa International, he was assigned as president of card services for Washington Mutual, Inc. since acquiring Providian Financial Corporation in
October 2005.

 Saunders was president and CEO of Providian from November 2001, and chairman of the board from May 2002, until Washington Mutual’s Purchasing of Providian in
2005.

 From 1997 until 2001, Saunders served as chairman and CEO of Fleet Credit Card Services.
</item 10>

<item 11>
Pramod Bhasin
Pramod Bhasin stepped down as President and CEO of Genpact, India's largest business process outsourcing (BPO) company, becoming non-executive Vice Chairman in
2011.
</item 11>

<item 12>
Bumble and bumble
Bumble and bumble Products, LLC is one of 27 brands owned by Estée Lauder Companies, Inc.

 It was founded as a New York City hair salon in 1977 by hairdresser and entrepreneur Michael Gordon.

 The company operates two flagship salons in Manhattan: a midtown location on East 56th Street and on the top two floors of The House of Bumble in the
Meatpacking District.
</item 12>

<item 13>
Alex Algard
Alex Algard is an Internet entrepreneur.

 He is the founder and former CEO of CarDomain, the founder and former CEO of Whitepages.com, and the founder and current CEO of Hiya.
</item 13>

<item 14>
Summit Behavioral Healthcare
Summit Behavioral Healthcare (Summit BHC) is a Brentwood, Tennessee-based behavioral health services company that owns and operates a large network of addiction
treatment centers throughout the United States.

 Originating in 2012, the company was founded by Trey Carter, former CEO of Acadia Healthcare.

 In March 2015, Chicago, IL based investment firm Flexpoint Ford provided Round 1 funding to launch Summit BHC's growth plan.
</item 14>

<item 15>
Luxify
Luxify is a Hong Kong-based company, providing an online marketplace for new, vintage and pre-owned luxury goods.

 The company manages an online marketplace website in which members buy and sell a variety of luxury goods.

 It was Hong Kong's first online marketplace to buy and sell luxury goods The site has over 15 categories, including real estate, watches, jewelry, luxury cars,
yachts, aircraft, luxury handbags, art, collectibles, furniture, antiques and fine wines & spirits.

 As of March 2016, the website had over 22,000 listings from luxury dealers from all over the world, making a US$18.6 billion marketplace.

 Luxify also has offices in Singapore and London and local partners in Shanghai and Jakarta.
</item 15>

<item 16>
Robin Chase
Robin Chase is a transportation entrepreneur.

 She is co-founder and former CEO of Zipcar.

 She is also the founder and former CEO of Buzzcar, a peer-to-peer car sharing service, acquired by Drivy.

 She also started the defunct GoLoco.org, a ride-sharing company.

 She is co-founder and Executive Chairman of Veniam, a vehicle network communications company.

 She authored the book, Peers Inc: How People and Platforms are Inventing the Collaborative Economy and Reinventing Capitalism.
</item 16>

<item 17>
Swarth Group
Swarth Group is a private equity company, owned by Israeli investor Shaul Shani.

 In 2007, it purchased Israeli ECI Telecom for $ 1.24 billion.

 The company headquarters are in Petah Tikva, Israel.

 The company specialises in Telecoms.

 In 2008, it acquired a 16.44% share of GVT Holding, which owns GVT Holland, and itself owns 22.9% of Brazilian telecom firm Global Village Telecom.

 The stake was purchased from Nochi Dankner's Discount Investment Corporation Ltd..

 In 2009 Swarth group sold its holding in GVT to Vivendi the deal reflects a 15.8% premium on the price paid for it by Swarth in 2008.
</item 17>

<item 18>
Triple Canopy
Triple Canopy, Inc., is a private security company that provides integrated security, mission support and risk management services to corporate, government and
non-profit clients.

 The firm was founded in May 2003 by veteran U.S. Army Special Forces Soldiers, including former Delta Operators.

 In June 2014 the firm merged with rival security contracting firm, Academi, formerly Blackwater, thus forming the new company Constellis Group.

 The new CEO of Constellis Group is the former CEO of Academi, Craig Nixon, and training facilities are to be consolidated at the existing Academi training
facility in North Carolina.

 It was staffed by, among others, a number of former Army Special Operations personnel, Special Forces Soldiers, Rangers, SEALs, MARSOC Critical Skills
Operators, other special operations personnel, and a select few law enforcement officers.

 Over 5,000 employees worked for Triple Canopy at the time of the merger.
</item 18>

<item 19>
Mike Long (American businessman)
Mike Long is an American business man, former CEO of several public companies, and currently a founding partner of Sulgrave Partners LLC.

 He served as the President and Chief Executive Officer of Continuum, an Austin, Texas IT consulting company, from 1991 to 1997, having started with Continuum
as a Director in 1983.

 In 1997, Long was named CEO of Healtheon Corporation (now WebMD), succeeding former CEO David Schnell.

 Long oversaw Healtheon's initial public offering, traveling between Europe and the United States to woo investors.

 Long was able to secure the required investment funds, and saw Healtheon's stock price rise from $8 to a high of $120.

 In 2002, Long was recruited to fix the financial struggles of Move, Inc., a company plagued by more than $4 billion in lawsuits and hemorrhaging tens of
millions of dollars a quarter.

 As Chief Executive Officer, Long was able to revive Homestore, Inc., by changing the business model, rebranding the company as Move, Inc. and returning it to
profitability.
</item 19>

<item 20>
Optimus S.A.
Optimus S.A. was a Polish company specializing in assembly of PCs, fiscal systems, and providing complex IT solutions for companies.In the 1990s Optimus was one
of the leaders of the Polish computer market.
</item 20>
=== END ITEM id=c6871e91ff11006d ===

=== ITEM id=5c0069f1fcafb20f ===
Gold sentences and facts:
Sentence 0:  It was the first election for Governor of Maine, taking place after Maine separated from Massachusetts and was recognized as a state on March 15, 1820.
  Fact 0.0: The election was the first election for Governor of Maine.
  Fact 0.1: The election took place after Maine separated from Massachusetts.
  Fact 0.2: Maine was recognized as a state on March 15, 1820.
Sentence 1:  Maine's separation from Massachusetts came as a result of The Missouri Compromise.
  Fact 1.0: Maine's separation from Massachusetts came as a result of The Missouri Compromise.
Sentence 2:  This election saw the virtually unanimous election of William King, the man most chiefly responsible for the push for Maine statehood.
  Fact 2.0: The election saw the virtually unanimous election of William King.
  Fact 2.1: William King was the man most chiefly responsible for the push for Maine statehood.
Sentence 3: William King (February 9, 1768June 17, 1852) was an American merchant, shipbuilder, army officer, and statesman from Bath, Maine.
  Fact 3.0: William King was born February 9, 1768.
  Fact 3.1: William King died June 17, 1852.
  Fact 3.2: William King was an American merchant.
  Fact 3.3: William King was an American shipbuilder.
  Fact 3.4: William King was an American army officer.
  Fact 3.5: William King was an American statesman.
  Fact 3.6: William King was from Bath, Maine.

Retrieved items:
<item 1>
George McMillin
George Johnson McMillin (November 25, 1889 – August 29, 1983 ) was a United States Navy Rear Admiral who served as the 38th and final Naval Governor of Guam.

 He graduated from the United States Naval Academy in 1911 and served as an officer during four separate conflicts: World War I, the occupation of the Dominican
Republic, the United States occupation of Veracruz, and World War II.

 He served on the staff of both the Naval Academy and the Naval War College as well.

 He is most remembered as the commander who surrendered Guamanian forces to a much larger Japanese force during the First Battle of Guam, only the second battle
of World War II involving the United States.

 He had previously evacuated all but one civilian American citizen from the island and attempted to rebuild defenses after a strong typhoon devastated the
island the year before.

 On December 8, 1941, Japanese forces invaded Guam and McMillin surrendered two days later.

 He spent the rest of the war at various Japanese prisoner of war camps.
</item 1>

<item 2>
Louisa Adams
Louisa Catherine Johnson Adams (February 12, 1775 – May 15, 1852), wife of John Quincy Adams, was First Lady of the United States from 1825 to 1829.

 The daughter of the American Consul in London, she was the first First Lady to be born outside the United States, or outside areas that were later to become
part of the United States, such as the Thirteen Colonies – a distinction that would not be replicated until 192 years later by Melania Trump.
</item 2>

<item 3>
History of the New Jersey State Constitution
Originally, the state of New Jersey was a single British colony, the Province of New Jersey.

 After the English Civil War, Charles II assigned New Jersey as a proprietary colony to be held jointly by Sir George Carteret and John Berkeley, 1st Baron
Berkeley of Stratton.

 Eventually, the collection of land fees, or quit-rents, from colonists proved inadequate for colonial profitability.

 Sir George Carteret sold his share of the colony to the Quakers in 1673.

 Following the sale, the land was divided into East and West Jersey.

 In 1681, West Jersey adopted a constitution.

 In 1683, East Jersey adopted one as well.

 In 1702, the colonies were united again under Anne, Queen of Great Britain, and adopted a constitution in 1776.
</item 3>

<item 4>
Henry Sawyer was a Philadelphia lawyer, civil-rights activist, and councilman whose Supreme Court arguments shaped Establishment Clause law. Kellogg executive
A. D. David Mackay was CEO from 2006 to 2011. George McKelvey and Dannel McCollum were Ohio and Illinois mayors; McCollum also wrote about his mother’s landmark
case. William King won Maine’s first gubernatorial election unopposed in 1820. Other entries cover Kentucky’s Sanders–Brown aging center
</item 4>

<item 5>
List of current United States first spouses
In the United States, the first spouse (first lady for women, first gentleman for men) is the term used to refer to the spouse of a chief executive - that is,
of the spouse of the President of the United States (the First Lady of the United States and the First Gentleman of the United States) and the spouses of the
governors of the 50 U.S. states and U.S. territories (Guam, Northern Mariana Islands, Puerto Rico, American Samoa, and the United States Virgin Islands) and the
spouse of the mayor of the District of Columbia.

 (The spouses of many mayors are often called the "first lady" or "first gentleman" of the city as well, and the use of the terms sometimes extends even to the
spouses of college presidents).
</item 5>

<item 6>
Province of New Jersey
The Province of New Jersey was one of the Middle Colonies of Colonial America and became the U.S. state of New Jersey in 1776.

 The province had originally been settled by Europeans as part of New Netherland, but came under English rule after the surrender of Fort Amsterdam in 1664,
becoming a proprietary colony.

 The English then renamed the province after the Isle of Jersey in the English Channel.

 The Dutch Republic reasserted control for a brief period in 1673–1674.

 After that it consisted of two political divisions, East Jersey and West Jersey, until they were united as a royal colony in 1702.

 The original boundaries of the province were slightly larger than the current state, extending into a part of the present state of New York, until the border
was finalized in 1773.
</item 6>

<item 7>
Elective Governor Acts of 1968
The acts were seen as a breakthrough for political reform both in Guam and the Virgin Islands.

 The Guam act was controversial, however, for authorizing federal auditing of the territory's accounts by the Interior Department—a practice that remained in
place as of 1995.
</item 7>

<item 8>
John Bowman (pioneer)
Col. John (Johannes) Bowman (17 December 1738 – May 4, 1784) was an 18th-century American pioneer, colonial militia officer and sheriff, the first appointed in
Lincoln County, Kentucky.

 In 1781 he also presided as a justice of the peace over the first county court held in Kentucky.

 The first county-lieutenant and military governor of Kentucky County during the American Revolutionary War, Col. Bowman also, served in the American
Revolution, many times, second in command to General George Rogers Clark, during the Illinois Campaign, which, at the time, doubled the size of the United
States.
</item 8>

<item 9>
Pottawatomie massacre
The Pottawatomie massacre occurred during the night of May 24 and the morning of May 25, 1856.

 In reaction to the sacking of Lawrence, Kansas by pro-slavery forces, John Brown and a band of abolitionist settlers—some of them members of the Pottawatomie
Rifles—killed five settlers north of Pottawatomie Creek in Franklin County, Kansas.

 This was one of the many bloody episodes in Kansas preceding the American Civil War, which came to be known collectively as Bleeding Kansas.

 Bleeding Kansas was largely brought about by the Missouri Compromise and the Kansas–Nebraska Act.
</item 9>

<item 10>
Henry Smith Lane
Henry Smith Lane (February 24, 1811 – June 19, 1881) was a United States Representative, Senator, and the 13th Governor of Indiana; he was by design the
shortest-serving Governor of Indiana, having made plans to resign the office should his party take control of the Indiana General Assembly and elect him to the
United States Senate.

 He held that office for only two days, and was known for his opposition to slavery.

 A Whig until the party collapsed, he supported compromise with the south.

 He became an early leader in the Republican Party starting in 1856 serving as the president of the first party convention, delivering its keynote address, and
was influential in the nomination of Abraham Lincoln.

 With the repeal of the Missouri Compromise, he became a full-fledged
</item 10>

<item 11>
Compromise of 1790
The Compromise of 1790 was a compromise between Alexander Hamilton on the one hand and Thomas Jefferson and James Madison whereby Hamilton won the decision for
the national government to take over and pay the state debts, while Jefferson and Madison obtained the national capital (District of Columbia) for the South.

 The compromise resolved the deadlock in Congress.

 Southerners were blocking the assumption of state debts by the treasury, thereby destroying the Hamiltonian program for building a fiscally strong nation
state.

 Northerners rejected the proposal, much desired by Virginians, to locate the permanent national capital on the Virginia-Maryland border.

 The compromise made possible the passage of the Residence and Funding (Assumption) Acts in July and August 1790.

 Historian Jacob Cooke says it is, "generally regarded as one of the most important bargains in American history, ranking just below the better known Missouri
Compromise and the Compromise of 1850."
</item 11>

<item 12>
John Biddle (Michigan politician)
John Biddle (March 2, 1792 – August 25, 1859) was a delegate to the United States Congress from the Michigan Territory.
</item 12>

<item 13>
Missouri Compromise
The Missouri Compromise is the title generally attached to the legislation passed by the 16th United States Congress on May 8, 1820.

 The measures provided for the admission of Maine as a state along with Missouri as a slave state, thus maintaining the balance of power between North and
South.

 As part of the compromise, slavery was prohibited North of the 36°30′ parallel, excluding Missouri.

 President James Monroe signed the legislation on April 6, 1820.
</item 13>

<item 14>
Benjamin Logan
Benjamin Logan (c.1742 – December 11, 1802) was an American pioneer, soldier, and politician from Shelby County, Kentucky.

 As colonel of the Kentucky County, Virginia militia during the American Revolutionary War, he was second-in-command of all the militia in Kentucky.

 He was also a leader in Kentucky's efforts to become a state.

 His brother, John Logan, was the first state treasurer of Kentucky.
</item 14>

<item 15>
Moses Grandy
Moses Grandy (  1786 - unknown), was an African-American author, abolitionist, and, for more than the first four decades of his life, an enslaved person.

 At eight years of age he became the property of his playmate, James Grandy and two years later he was hired out for work.

 The monies Moses earned were collected and held until James Grandy turned 21.

 Grandy helped build the Great Dismal Swamp Canal and learned how to navigate boats.

 It was that skill that led him to be made commander of several boats that traveled the canal and Pasquotank River, transporting merchandise from Elizabeth
City, North Carolina to Norfolk, Virginia.

 The position allowed him to be better fed, shod and dressed.

 Able to keep a portion of his earnings, Grandy arranged to buy his freedom twice and twice his owners kept the money and held him in slavery.

 An arrangement was made for an honorable man to buy him and Grandy earned the money to buy his freedom a third time, this time successfully.
</item 15>

<item 16>
Parallel 36°30′ north
The parallel 36°30′ north is a circle of latitude that is 36 and one-half degrees north of the equator of the Earth.

 This parallel of latitude is particularly significant in the history of the United States as the line of the Missouri Compromise, which was used to divide the
prospective slave and free states west of the Mississippi River, with the exception of Missouri, which is mostly north of this parallel.
</item 16>

<item 17>
1st Virginia State Regiment
The 1st Virginia State Regiment was a regiment of Virginia Militia that fought during the American Revolutionary War.

 The regiment was authorized by the General Assembly of the Commonwealth of Virginia in December 1776 as a force of regular troops for the Commonwealth's
defense.

 In 1777, Virginia had difficulty meeting its quota for the regular line of the Continental Army.

 As a result, in July 1777 under the command of Colonel George Gibson, the regiment began a march North to temporarily join the Continental Army in the
Philadelphia Campaign.

 In January 1778, the Virginia General Assembly passed an act directing that the 1st Virginia State Regiment "now in Continental service, be continued in said
service instead of the Ninth Virginia Regiment, made prisoners by the enemy in the Battle of Germantown."

 The regiment camped at Valley Forge in the winter of 1777-78 and at Middlebrook in the winter of 1778-79 and participated in the Battle of Monmouth.

 The regiment remained in the service of the Continental Army until late 1779 when redeployed Virginia.
</item 17>

<item 18>
Anti-Nebraska movement
The Anti-Nebraska movement was a political alignment in the United States formed in opposition to the Kansas-Nebraska Act of 1854 and to its repeal of the
Missouri Compromise provision forbidding slavery in U.S. territories north of latitude 36° 30' N.

 (At the time, the name "Nebraska" could loosely refer to areas west of the Missouri River.)
</item 18>

<item 19>
William King (governor)
William King (February 9, 1768June 17, 1852) was an American merchant, shipbuilder, army officer, and statesman from Bath, Maine.

 A proponent of statehood for Maine, he became its first governor when it separated from Massachusetts in 1820.
</item 19>

<item 20>
Maine gubernatorial election, 1820
The 1820 Maine gubernatorial election took place on April 3, 1820.

 It was the first election for Governor of Maine, taking place after Maine separated from Massachusetts and was recognized as a state on March 15, 1820.

 Maine's separation from Massachusetts came as a result of The Missouri Compromise.

 This election saw the virtually unanimous election of William King, the man most chiefly responsible for the push for Maine statehood.

 He had no opponents.
</item 20>
=== END ITEM id=5c0069f1fcafb20f ===

=== ITEM id=ce81d66213e509b5 ===
Gold sentences and facts:
Sentence 0: Natural Born Killers Theatrical release poster Directed by Oliver Stone Produced by Jane Hamsher Don Murphy Clayton Townsend Screenplay by Richard Rutowski Oliver Stone David Veloz Story by Quentin Tarantino Starring Woody Harrelson Juliette Lewis Robert Downey , Jr . Tommy Lee Jones Tom Sizemore Cinematography Robert Richardson Edited by Hank Corwin Brian Berdan Production company Regency Enterprises Distributed by Warner Bros . Release date August 26 , 1994 ( 1994 - 08 - 26 ) Running time 119 minutes Country United States Language English Japanese Navajo Budget $34 million Box office $50.3 million
  Fact 0.0: Natural Born Killers has a theatrical release poster.
  Fact 0.1: Natural Born Killers was directed by Oliver Stone.
  Fact 0.2: Natural Born Killers was produced by Jane Hamsher.
  Fact 0.3: Natural Born Killers was produced by Don Murphy.
  Fact 0.4: Natural Born Killers was produced by Clayton Townsend.
  Fact 0.5: Natural Born Killers has a screenplay by Richard Rutowski.
  Fact 0.6: Natural Born Killers has a screenplay by Oliver Stone.
  Fact 0.7: Natural Born Killers has a screenplay by David Veloz.
  Fact 0.8: Natural Born Killers has a story by Quentin Tarantino.
  Fact 0.9: Natural Born Killers stars Woody Harrelson.
  Fact 0.10: Natural Born Killers stars Juliette Lewis.
  Fact 0.11: Natural Born Killers stars Robert Downey, Jr.
  Fact 0.12: Natural Born Killers stars Tommy Lee Jones.
  Fact 0.13: Natural Born Killers stars Tom Sizemore.
  Fact 0.14: Natural Born Killers has cinematography by Robert Richardson.
  Fact 0.15: Natural Born Killers was edited by Hank Corwin.
  Fact 0.16: Natural Born Killers was edited by Brian Berdan.
  Fact 0.17: Natural Born Killers was produced by Regency Enterprises.
  Fact 0.18: Natural Born Killers was distributed by Warner Bros.
  Fact 0.19: Natural Born Killers has a release date of August 26, 1994.
  Fact 0.20: Natural Born Killers has a running time of 119 minutes.
  Fact 0.21: Natural Born Killers is from the United States.
  Fact 0.22: Natural Born Killers has English, Japanese and Navajo languages.
  Fact 0.23: Natural Born Killers had a budget of $34 million.
  Fact 0.24: Natural Born Killers had a box office of $50.3 million.
Sentence 1: Natural Born Killers is a 1994 American satirical black comedy crime film directed by Oliver Stone and starring Woody Harrelson , Juliette Lewis , Robert Downey Jr. , Tom Sizemore , and Tommy Lee Jones . The film was released in the United States on August 26 , 1994 . The film tells the story of two victims of traumatic childhoods who became lovers and mass murderers , and are irresponsibly glorified by the mass media .
  Fact 1.0: Natural Born Killers is a 1994 American satirical black comedy crime film.
  Fact 1.1: Natural Born Killers was directed by Oliver Stone.
  Fact 1.2: Natural Born Killers stars Woody Harrelson.
  Fact 1.3: Natural Born Killers stars Juliette Lewis.
  Fact 1.4: Natural Born Killers stars Robert Downey Jr.
  Fact 1.5: Natural Born Killers stars Tom Sizemore.
  Fact 1.6: Natural Born Killers stars Tommy Lee Jones.
  Fact 1.7: Natural Born Killers was released in the United States on August 26, 1994.
  Fact 1.8: The film tells the story of two victims of traumatic childhoods.
  Fact 1.9: The two victims became lovers.
  Fact 1.10: The two victims became mass murderers.
  Fact 1.11: The two victims are irresponsibly glorified by the mass media.

Retrieved items:
<item 1>
Natural Born Killers
Jump up ^ `` Natural Born Killers '' . Hollywood.com . Retrieved August 21 , 2016 . Jump up ^ Hirsch , Foster ( 2004 ) . Detours and Lost Highways : A Map of
Neo-Noir . Hal Leonard Corporation . p. 266 . ISBN 161774784X . Jump up ^ Lavington , Stephen . Oliver Stone . London : Virgin Books , 2004 . Jump up ^ Leong ,
Ian , Mike Sell , and Kelly Thomas . `` Mad Love , Mobile Homes , and Dysfunctional Dicks . '' The Road Movie Book . Ed . Steven Cohan and Ina Rae Hark ( 1997 )
: 70 -- 89 . Jump up ^ `` Natural Born Killers '' . Box Office Mojo . Retrieved 2007 - 01 - 12 . Jump up ^ Corliss , Richard ( 1994 - 08 - 24 ) . `` Stone Crazy
'' . Time Magazine . Retrieved 2008 - 11 - 23 .
</item 1>

<item 2>
Natural Born Killers
As Stone himself says , `` In its own way , Natural Born Killers is ultimately a very optimistic film about the future . It 's about freedom , and the ability
of every human being to get it . '' Release Box Office This section needs expansion . You can help by adding to it . ( November 2014 ) In its opening weekend ,
Natural Born Killers grossed a total of $11,166,687 in 1,510 theaters . As of January 12 , 2007 , the film had grossed a total of $50,282,766 domestically ,
compared to its $34 million budget . Critical response The film received a mixed critical response . As of December 1 , 2017 , the review aggregator Rotten
Tomatoes records an average response of 46 % , based on 37 reviews . However , Metacritic records a score of 74 out of 100 based on 20 reviews . Roger Ebert of
the Chicago Sun - Times gave the film four stars out of four and wrote , `` Seeing this movie once is not enough . The first time is for the visceral experience
, the second time is for the meaning . ''
</item 2>

<item 3>
Natural Born Killers
Natural Born Killers - Wikipedia Natural Born Killers Jump to : navigation , search Not to be confused with Natural Born Killaz . Natural Born Killers
Theatrical release poster Directed by Oliver Stone Produced by Jane Hamsher Don Murphy Clayton Townsend Screenplay by Richard Rutowski Oliver Stone David Veloz
Story by Quentin Tarantino Starring Woody Harrelson Juliette Lewis Robert Downey , Jr . Tommy Lee Jones Tom Sizemore Cinematography Robert Richardson Edited by
Hank Corwin Brian Berdan Production company Regency Enterprises Distributed by Warner Bros . Release date August 26 , 1994 ( 1994 - 08 - 26 ) Running time 119
minutes Country United States Language English Japanese Navajo Budget $34 million Box office $50.3 million Natural Born Killers is a 1994 American satirical
black comedy crime film directed by Oliver Stone and starring Woody Harrelson , Juliette Lewis , Robert Downey Jr. , Tom Sizemore , and Tommy Lee Jones . The
film was released in the United States on August 26 , 1994 .
</item 3>

<item 4>
Natural Born Killers
The Observer . paragraph 19 . Retrieved 22 July 2010 . Jump up ^ `` Oliver Stone ' loves ' Indian cinema '' . BBC News . October 27 , 2010 . Jump up ^ `` MOVIES
: Natural Born Actor : Comic titan Rodney Dangerfield is getting respect for his performance as a hateful dad in ' Natural Born Killers . ' '' . LA Times .
Retrieved 2013 - 05 - 27 . ^ Jump up to : `` Director 's Commentary ( DVD Extra ) '' . Jump up ^ `` Coke Lore : Polar Bears -- Advertising Case History '' . The
Coca - Cola Company . Retrieved 20 October 2010 . Jump up ^ `` Natural Born Thriller '' . Los Angeles Times . October 1994 . Jump up ^ `` An Interview with
Charlie Clouser '' . Scene Magazine . September 1996 . Jump up ^ `` Box Set : NIN On `` Doing The Soundtrack For Natural Born Killers '' `` . MTV.com .
Retrieved 2008 - 02 - 18 . Jump up ^ `` Natural Born Killers '' .
</item 4>

<item 5>
Natural Born Killers
Nytimes.com ( 1996 - 04 - 14 ) . Retrieved on 2014 - 05 - 22 . Jump up ^ Natural Born Killers ( Unrated Director 's Cut ) ( Blu - ray ) : Woody Harrelson ,
Juliette Lewis , Tom Sizemore , Oliver Stone : Movies & TV . Amazon.com . Retrieved on 2014 - 05 - 22 . Jump up ^ `` ' Natural Born Killers ' Is Banned in
Ireland '' . NY Times . Retrieved 2013 - 05 - 26 . Jump up ^ `` Irish Film Institute - Natural Born Killers '' . Irish Film Institute . Retrieved 2013 - 05 - 26
. Jump up ^ ( 1 ) Archived March 19 , 2015 , at the Wayback Machine . Jump up ^ `` Natural Born Killers given video release '' . The Guardian . London . May 16
, 2001 .
</item 5>

<item 6>
Natural Born Killers
Time Magazine . Retrieved 2008 - 11 - 23 . Jump up ^ Ebert , Roger ( August 26 , 1994 ) . `` Natural Born Killers '' . Chicago Sun - Times . Retrieved 2007 - 01
- 12 . Jump up ^ Hinson , Hal ( August 26 , 1994 ) . `` Natural Born Killers '' . The Washington Post . Retrieved 2007 - 01 - 12 . Jump up ^ Maslin , Janet (
August 26 , 1994 ) . `` Natural Born Killers ; Young Lovers With a Flaw That Proves Fatal '' . The New York Times . Retrieved 2007 - 01 - 12 . Jump up ^
Berardinelli , James . `` Natural Born Killers '' . ReelViews . Retrieved 2017 - 07 - 10 . Jump up ^ FILM ; With Video , ' Cut ! ' Need n't Be the Director 's
Final Word - New York Times . Nytimes.com ( 1996 - 04 - 14 ) .
</item 6>

<item 7>
Natural Born Killers
The Guardian . London . May 16 , 2001 . Jump up ^ 25 Most Controversial Movies Ever , Entertainment Weekly ( archived at Internet Archive ) , 2010 - 01 - 06 ,
Archived from the original on January 6 , 2010 , retrieved 2016 - 06 - 10 CS1 maint : Unfit url ( link ) Further reading Hamsher , Jane ( 1998 ) . Killer
Instinct . Broadway . Hanley , Jason . ( 2001 ) `` Natural Born Killers : Music and Image in Postmodern Film , '' in Postmodern Music / Postmodern Thought ,
Routledge . ed . Joseph Auner and Judy Lochhead , pp. 335 -- 359 . External links Wikiquote has quotations related to : Natural Born Killers Natural Born
Killers on IMDb Natural Born Killers at Box Office Mojo Natural Born Killers at Rotten Tomatoes Natural Born Killers at Metacritic `` Natural Born Killers :
Beyond Good and Evil '' , by Heidi Nelson Hochenedel , Ph. D .
</item 7>

<item 8>
Natural Born Killers
McClusky and his guards are then quickly massacred by hordes of inmates . Mickey and Mallory steal a van and kill the last guard ; Owen 's fate is unknown .
Escaping to a rural location , they give a final interview to Gale , whose ear they have seemingly removed ( implied , but as a camera track reveals ) , before
they tell him he must die also . He attempts various arguments to change their minds , finally appealing to their trademark practice of leaving one survivor ;
Mickey informs him they are leaving a witness to tell the tale , his camera . Gale accepts his fate and extends his arms as if on a cross as they shoot him dead
while his unattended camera continues to roll . The couple is shown several years later , in an RV , with Mickey driving and a pregnant Mallory watching their
two children play . Cast Main article : List of Natural Born Killers characters Woody Harrelson as Mickey Knox Juliette Lewis as Mallory Wilson Knox Robert
Downey , Jr. as Wayne Gale Tom Sizemore as Detective Jack Scagnetti Tommy Lee Jones as Warden Dwight McClusky Rodney Dangerfield as Ed Wilson Edie McClurg as
Mrs.
</item 8>

<item 9>
Natural Born Killers
Retrieved 2016 - 01 - 06 . Jump up ^ 25 Most Controversial Movies Ever , Entertainment Weekly , 9 June 2006 Jump up ^ Hamsher , Jane ( 1998 ) . Killer Instinct
. Broadway . pp. 48 -- 51 . ISBN 0 - 7679 - 0075 - 8 . ^ Jump up to : `` Oliver Stone Interview with Charlie Rose '' . Retrieved 2008 - 11 - 25 . Jump up ^
Fuller , Graham ( 1998 ) . `` Graham Fuller / 1993 '' . In Peary , Gerald . Quentin Tarantino : Interviews . University Press of Mississippi . pp. 57 -- 59 .
ISBN 1 - 57806 - 051 - 6 . ^ Jump up to : `` ' Chaos Rising : The Storm Around Natural Born Killers ' ( DVD Featurette ) '' . Jump up ^ Cadwalladr , Carole ( 18
July 2010 ) . `` Oliver Stone and the politics of film - making '' . The Observer . paragraph 19 .
</item 9>

<item 10>
Natural Born Killers
( 2017 ) Retrieved from `` https://en.wikipedia.org/w/index.php?title=Natural_Born_Killers&oldid=819366442 '' Categories : 1994 films 1990s crime films 1990s
drama films American films American black comedy films American crime drama films American independent films American satirical films English - language films
Film duos Films about psychopaths Films directed by Oliver Stone Films set in the 1990s Films set in Arizona Films set in Illinois Films set in Indiana Films
set in New Mexico Films shot in multiple formats Films with live action and animation Incest in film Matricide in fiction Obscenity controversies in film
Patricide in fiction Regency Enterprises films Road movies Screenplays by Oliver Stone Screenplays by Quentin Tarantino Serial killer films Venice Grand Special
Jury Prize winners Warner Bros.
</item 10>

<item 11>
Natural Born Killers
Notorious for its violent content and inspiring `` copycat '' crimes , the film was named the eighth most controversial film in history by Entertainment Weekly
in 2006 . Contents ( hide ) 1 Plot 1.1 Prologue 1.2 Part I 1.3 Part II 1.4 Part III 2 Cast 3 Production 4 Style 5 Release 5.1 Box office 5.2 Critical response 6
Controversies 6.1 Censorship 6.2 `` Copycat '' crimes 7 Soundtrack 8 See also 9 References 10 Further reading 11 External links Plot This article 's plot
summary may be too long or excessively detailed . Please help improve it by removing unnecessary details and making it more concise . ( November 2015 ) ( Learn
how and when to remove this template message ) Prologue Mickey Knox and his wife Mallory stop at a diner in the New Mexico desert . A duo of rednecks arrive and
one begins sexually harassing Mallory while she is dancing . She briefly encourages him before beating him to a pulp , screaming `` How sexy am I now , huh
flirty boy ? '' .
</item 11>

<item 12>
Natural Born Killers
Wilson Ross Malinger as Kevin Wilson Russell Means as Warren Red Cloud , Sr. aka The Navajo Man Lanny Flaherty as Earl Evan Handler as David Balthazar Getty as
Gas station attendant Richard Lineback as Sonny Kirk Baltz as Roger Steven Wright as Dr.
</item 12>

<item 13>
Natural Born Killers
Filming locations included the Rio Grande Gorge Bridge just west of Taos , New Mexico , where the wedding scene was filmed , and Stateville Correctional Center
in Joliet , Illinois , where the prison riot was filmed . In Stateville , 80 % of the prisoners are incarcerated for violent crimes . For the first two weeks on
location at the prison , the extras were actual inmates with rubber weapons . For the subsequent two weeks , 200 extras were needed because the Stateville
inmates were on lockdown . According to Tom Sizemore , during filming on the prison set , Stone would play African tribal music at full blast between takes to
keep the frantic energy up . Whilst shooting the POV scene wherein Mallory runs into the wire mesh , director of photography Robert Richardson broke his finger
and the replacement cameraman cut his eye . According to Oliver Stone , he was n't too popular with the camera department on set that day . For the scenes
involving rear projection , the projected footage was shot prior to principal photography , then edited together , and projected onto the stage , behind the
live actors .
</item 13>

<item 14>
Natural Born Killers
The film was released in the United States on August 26 , 1994 . The film tells the story of two victims of traumatic childhoods who became lovers and mass
murderers , and are irresponsibly glorified by the mass media . The film is based on an original screenplay by Quentin Tarantino that was heavily revised by
writer David Veloz , associate producer Richard Rutowski , and director Stone ; Tarantino received story credit . Jane Hamsher , Don Murphy , and Clayton
Townsend produced the film , with Arnon Milchan , Thom Mount , and Stone as executive producers . The film was released theatrically on August 26 , 1994 in the
United States , February 24 , 1995 and premiered on Venice Film Festival on August 29 , 1994 . The film was a box office success , grossing over $50 million
against a production budget of $34 million , and received generally mixed to positive reviews from critics , who praised the cast 's performances , the movie 's
humor , plot , and combination of action and romance , but found the film much too violent and graphic .
</item 14>

<item 15>
Natural Born Killers
Style Natural Born Killers is shot and edited in a frenzied and psychedelic style consisting of black and white , animation , and other unusual color schemes ,
and employing a wide range of camera angles , filters , film stocks , lenses , and special effects . Much of the film is told via parodies of television shows ,
including a scene ( I Love Mallory ) presented in the style of a sitcom about a dysfunctional family . Commercials which were commonly on the air at the time of
the film 's release make brief , intermittent appearances . In his DVD director 's commentary , Stone goes into great detail about the look of the film ,
explaining scene by scene why a particular look was chosen for a particular scene . According to Hollywood.com , Natural Born Killers is a satirical crime film
, while Foster Hirsch deemed it `` the crime film as would - be social and cultural satire '' . Stone considered it his road film , specifically naming Bonnie
and Clyde as a source of inspiration .
</item 15>

<item 16>
Natural Born Killers
Stone considered it his road film , specifically naming Bonnie and Clyde as a source of inspiration . The famous death scene in Bonnie and Clyde used innovative
editing techniques provided by multiple cameras shot from different angles at different speeds ; this sporadic interchange between fast - paced and slow -
motion editing that concludes Arthur Penn 's film is used throughout the entirety of Natural Born Killers . Furthermore , both films fall under the road film
genre through their constant challenges of the society in which the characters live . While Bonnie and Clyde attempt to disintegrate the weakened economic and
social landscape of the 1930s , Mickey and Mallory try to free America from the overarching conventions which influence the common masses , primarily the media
. However , whilst Bonnie and Clyde concludes with a pessimistic outlook regarding individual freedom within the American sphere of influence , Oliver Stone
sees Natural Born Killers as having an optimistic finale . In Bonnie and Clyde , the police 's ambush of the couple exhibits the empirical control of law
enforcement over the individual . Natural Born Killers , however , ends with the couple symbolically destroying the mass media , as represented by Wayne Gale ,
and successfully fleeing together to live a relatively `` normal '' life .
</item 16>

<item 17>
Natural Born Killers
Emil Reingold Pruitt Taylor Vince as Deputy Warden Kavanaugh Joe Grifasi as Deputy Sheriff Duncan Homolka Everett Quinton as Deputy Wurlitzer Marshall Bell as
Deputy Peter Crombie as Intense cop Grand L. Bush as Prison inmate Louis Lombardi as Deputy `` Sparky '' Dale Dye as Dale Wrigley Corey Everson as Mallory Knox
in TV reconstruction O - Lan Jones as Mabel James Gammon ( uncredited ) as Redneck buddy Mark Harmon ( uncredited ) as Mickey Knox in TV reconstruction Adrien
Brody and David Pasquesi ( uncredited ) as Gale 's cameramen Arliss Howard ( uncredited ) as Owen Traft , Mickey and Mallory 's Guardian angel / The Demon
Deleted scenes Ashley Judd as Grace Mulberry Rachel Ticotin as Prosecutor Wanda Bisbing Peter and David Paul as Simon and Norman Hun Denis Leary and Bret Hart
as Prison inmates Production Natural Born Killers was based upon a screenplay written by Quentin Tarantino , in which a married couple suddenly decide to go on
a killing spree .
</item 17>

<item 18>
Natural Born Killers
Dre `` Born Bad '' -- Juliette Lewis `` Fall of the Rebel Angels '' ( Edit ) -- Sergio Cervetti `` Forkboy '' -- Lard `` Batonga in Batongaville '' ( Edit ) --
`` A Warm Place '' ( Edit ) -- Nine Inch Nails `` Allah , Mohammad , Char , Yaar '' -- Nusrat Fateh Ali Khan `` The Future '' ( Edit ) -- Leonard Cohen `` What
Would U Do ? '' -- Tha Dogg Pound Tracks 10 , 13 , 18 , 20 , 23 , and 25 are assembled from various recordings and dialogue from the film . See also Film in the
United States portal 1990s portal Charles Starkweather References Jump up ^ `` NATURAL BORN KILLERS ( 18 ) '' . British Board of Film Classification . December
20 , 1994 . Retrieved September 25 , 2014 . ^ Jump up to : `` Natural Born Killers ( 1994 ) '' . Box Office Mojo. 1994 - 10 - 18 . Retrieved 2016 - 01 - 06 .
</item 18>

<item 19>
Natural Born Killers
D . `` Natural Born Copycats '' , a 2002 article from The Guardian on Stone 's response to claims that the film inspired several murders . Films by Oliver Stone
Films directed Feature Seizure ( 1974 ) The Hand ( 1981 ) Salvador ( 1986 ) Platoon ( 1986 ) Wall Street ( 1987 ) Talk Radio ( 1988 ) Born on the Fourth of July
( 1989 ) The Doors ( 1991 ) JFK ( 1991 ) Heaven & Earth ( 1993 ) Natural Born Killers ( 1994 ) Nixon ( 1995 ) U Turn ( 1997 ) Any Given Sunday ( 1999 )
Alexander ( 2004 ) World Trade Center ( 2006 ) W. ( 2008 ) Wall Street : Money Never Sleeps ( 2010 ) Savages ( 2012 ) Snowden ( 2016 ) Documentaries Persona Non
Grata ( 2003 ) Comandante ( 2003 ) Looking for Fidel ( 2004 ) South of the Border ( 2009 ) The Untold History of the United States ( 2012 series ) The Putin
Interviews ( 2017
</item 19>

<item 20>
Natural Born Killers
Entertainment Weekly ranked the film as the eighth most controversial film ever . `` Copycat '' crimes Main article : Natural Born Killers copycat crimes From
almost the moment of its release , the film has been accused of encouraging and inspiring numerous murderers in North America , including the Heath High School
shooting and the Columbine High School massacre . Soundtrack Main article : Natural Born Killers ( soundtrack ) The soundtrack was released August 23 , 1994 by
Interscope Records . `` Waiting for the Miracle '' ( Edit ) -- Leonard Cohen `` Shitlist '' -- L7 `` Moon Over Greene County '' ( Edit ) -- Dan Zanes `` Rock N
Roll Nigger '' ( Flood Remix ) -- Patti Smith `` Sweet Jane '' ( Edit ) -- Cowboy Junkies `` You Belong to Me '' -- Bob Dylan `` The Trembler '' ( Edit ) --
Duane Eddy `` Burn '' -- Nine Inch Nails `` Route 666 '' -- BB Tone Brian Berdan featuring Robert Downey Jr .
</item 20>
=== END ITEM id=ce81d66213e509b5 ===

=== ITEM id=bf7ff7967eba690d ===
Gold sentences and facts:
Sentence 0: Grantley Jonathan "Grant" Nicholas (born 12 November 1967) is a Welsh musician, best known as the lead singer and lead guitarist of the rock band Feeder.
  Fact 0.0: Grantley Jonathan "Grant" Nicholas was born on 12 November 1967.
  Fact 0.1: Grant Nicholas is a Welsh musician.
  Fact 0.2: Grant Nicholas is best known as the lead singer of the rock band Feeder.
  Fact 0.3: Grant Nicholas is best known as the lead guitarist of the rock band Feeder.
Sentence 1: Danny Shirley (born August 12, 1956) is an American country music singer.
  Fact 1.0: Danny Shirley was born on August 12, 1956.
  Fact 1.1: Danny Shirley is an American country music singer.

Retrieved items:
<item 1>
Yorktown Heights (album)
Yorktown Heights was the only solo album by Feeder frontman Grant Nicholas.

 The album was released on 11 August 2014 in the United Kingdom and recorded during 2013, being a year after Nicholas announced at Feeder's final show of 2012
at the Brixton Academy that the band would be taking a break.

 It was with the first airplay of ""Soul Mates"" on the BBC Radio 2 show "The Dermot O'Leary Show" on 31 May 2014, that Grant's solo career made its radio
debut.
</item 1>

<item 2>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 2>

<item 3>
Danny Shirley
Danny Shirley (born August 12, 1956) is an American country music singer.

 He is best known as the lead singer of the country rock band Confederate Railroad, a role he has held since its formation in 1987.
</item 3>

<item 4>
Grant Nicholas
Grantley Jonathan "Grant" Nicholas (born 12 November 1967) is a Welsh musician, best known as the lead singer and lead guitarist of the rock band Feeder.
</item 4>

<item 5>
Raindancer
Raindancer was an electroacoustic rock band formed in Newport, Wales in the early 1990s.

 The band featured Grant Nicholas and Jon Lee, who later became founding members of Feeder.
</item 5>

<item 6>
The Shins
The Shins are an American indie rock band from Albuquerque, New Mexico, formed in 1996.

 The band's current lineup consists of James Mercer (vocals, guitar, songwriter), Jon Sortland (drums), Mark Watrous (guitar), Casey Foubert (guitar), Yuuki
Matthews (bass), and Patti King (keyboards).

 The band is based in Portland, Oregon.
</item 6>

<item 7>
Barry Andrews (musician)
Barry Andrews (born 12 September 1956, West Norwood, London) is a vocalist and keyboardist.

 He is a former member of the bands XTC and League of Gentlemen with Robert Fripp, and was co-founder of Shriekback.

 He has collaborated with Brian Eno on several projects, most recently guesting on keyboards for the 2005 album "Another Day On Earth".

 Andrews also played on the 1980 Iggy Pop album "Soldier" with David Bowie, Ivan Kral, Glen Matlock and Klaus Kruger.
</item 7>

<item 8>
Side by Side (Feeder song)
"Side By Side" is a download-only single by the British rock band Feeder.

 The song was released on 27 March 2011 to support victims of the 2011 Tōhoku earthquake and tsunami in Japan.

 The track was originally written and demoed during the sessions for "Renegades" album campaign with a view of appearing on the album.

 The song was later released, when Grant Nicholas felt that the song's chorus fitted in with the tsunami disaster.

 Before its release, the track went under the working title of "Barbarella".
</item 8>

<item 9>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 9>

<item 10>
Diamond Rio
Diamond Rio is an American country and Christian country music band.

 The band was founded in 1982 as an attraction for the Opryland USA theme park in Nashville, Tennessee, and was originally known as the Grizzly River Boys, then
the Tennessee River Boys.

 It was founded by Matt Davenport, Danny Gregg, and Ty Herndon, the last of whom became a solo artist in the mid-1990s.

 After undergoing several membership changes in its initial years, the band has consisted of the same six members since 1989: Marty Roe (lead vocals, rhythm
guitar), Gene Johnson (mandolin, guitar, fiddle, tenor vocals), Jimmy Olander (lead guitar, Dobro, banjo), Brian Prout (drums), Dan Truman (keyboards, organ,
synthesizer), and Dana Williams (bass guitar, baritone vocals).
</item 10>

<item 11>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 11>

<item 12>
Don't Stop Believing (TV series)
Don't Stop Believing is a British television talent show that aired on Channel 5 in summer 2010.

 It was inspired by the musical comedy-drama "Glee", which airs in the United States on the Fox network.

 The series featured live shows in which musical performance groups competed against each other, with viewers voting on the winner.

 Solo singers were also sought to join a group to represent the United Kingdom on the American glee club circuit.

 The show was hosted by Emma Bunton, and judged by Anastacia, Duncan James, Tamzin Outhwaite and Charles "Chucky" Klapow.

 The programme was shown in simulcast on Irish TV channel 3e and repeated a week later on parent channel TV3 Ireland.

 The show was not renewed for a second series due to low ratings.
</item 12>

<item 13>
Buck Rogers (song)
"Buck Rogers" is the eleventh single by Feeder.

 It was the first single to be taken from the "Echo Park" album and was released on The Echo Label.

 The track reached number 5 in the UK Singles Chart after its release on 8 January 2001.

 The group had originally not intended the track to be one of theirs, as frontman and main songwriter of the band Grant Nicholas, originally wrote "Buck Rogers"
for SR-71, only for producer Gil Norton and A&R staff of Echo to convince the band they could have a hit with it themselves, after hearing a demo recorded by
Feeder.

 It continues to be played on UK alternative radio stations as a classic hit of its genre during the early 2000s.
</item 13>

<item 14>
Dan Clark
Daniel Gregory Clark (born 3 July 1976 in Bromley, London) is an English actor, comedian, writer, director, and singer.

 He is best known for playing Don Danbury on the BBC Three sitcom "How Not to Live Your Life", which he also wrote, co-produced, and sometimes directed.

 He has been a regular on the British comedy scene as both a sketch and stand-up comedian.
</item 14>

<item 15>
Renegades (band)
Renegades were a British rock band (not to be confused with the sixties band "The Renegades"), which started out as a side-project from two members of the band
Feeder, featuring guitarist Grant Nicholas and bassist Taka Hirose, before becoming a pseudonym name for Feeder themselves.

 Nicholas formed Renegades alongside Hirose with Karl Brazil from Ben's Brother, who completed the group and a 4-track EP was then recorded.

 Soon later, Renegades became an alternative name for Feeder at various concerts where they would play an entire show pretending not to be Feeder, but a
different band with the same members.

 If Feeder songs released before the "Renegades" album were to be played, the band would announce that they're covering Feeder songs.

 Grant Nicholas once introduced "Tangerine" as "A cover of a song from a band we know".
</item 15>

<item 16>
Tony Hiller
Anthony Toby "Tony" Hiller (born 30 July 1927) is a British songwriter.

 He began his musical career as a member of the song and dance duo The Hiller Brothers, sharing the stage with his brother Irving.

 The Hiller Brothers appeared with many artists of the time including Alma Cogan, Tommy Cooper, Val Doonican, Matt Monro, The Shadows, Bernard Manning, Kathy
Kirby, Roger Whittaker, Rip Taylor, Gene Vincent, Lance Percival, Tessie O'Shea, Frank Ifield, Deep River Boys, The Dallas Boys, Clark Brothers, Paul Melba and
Ray Burns.
</item 16>

<item 17>
Nicholas Hytner
Sir Nicholas Robert Hytner (born 7 May 1956) is an English theatre director, film director, and film producer.

 He was previously the Artistic Director of London's National Theatre.

 His major successes while director include "Miss Saigon", "The History Boys" and "One Man, Two Guvnors".
</item 17>

<item 18>
Fayard Nicholas
Fayard Antonio Nicholas (October 20, 1914 – January 24, 2006) was an American choreographer, dancer and actor.

 He and his younger brother Harold Nicholas made up the Nicholas Brothers tap-dance duo, who starred in the MGM musicals "An All-Colored Vaudeville Show"
(1935), "Stormy Weather" (1943), "The Pirate" (1948), and "Hard Four" (2007).

 The Nicholas brothers also starred in the 20th Century-Fox musicals "Down Argentine Way" (1940), "Sun Valley Serenade" (1941), and "Orchestra Wives" (1942).
</item 18>

<item 19>
The Brightlights
The Brightlights are a four-piece British indie rock band from Grimsby in North East Lincolnshire.

 They released their debut single, "Inspired By", on 5 November 2007.

 The single was produced by Feeder frontman Grant Nicholas.
</item 19>

<item 20>
Confederate Railroad
Confederate Railroad is an American country rock–Southern rock band founded in 1987 in Marietta, Georgia, by Danny Shirley (lead vocals, rhythm guitar), Michael
Lamb (lead guitar), Mark Dufresne (drums), Chris McDaniel (keyboards), Warren "Gates" Nichols (steel guitar) and Wayne Secrest (bass guitar).

 After serving as a backing band for outlaw country acts David Allan Coe and Johnny Paycheck, the band signed to a recording contract with Atlantic Records,
releasing their self-titled debut album that year.

 In the 1990s, they released four more albums for Atlantic.
</item 20>
=== END ITEM id=bf7ff7967eba690d ===
