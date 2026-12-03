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

=== ITEM id=41b4f78d7140181a ===
Gold sentences and facts:
Sentence 0: The European Central Bank had stepped up the buying of member nations debt. In response to the crisis of 2010, some proposals have surfaced for a collective European bond issue that would allow the central bank to purchase a European version of US Treasury bills. To make European sovereign debt assets more similar to a US Treasury, a collective guarantee of the member states' solvency would be necessary.[b] But the German government has resisted this proposal, and other analyses indicate that "the sickness of the euro" is due to the linkage between sovereign debt and failing national banking systems. If the European central bank were to deal directly with failing banking systems sovereign debt would not look as leveraged relative to national income in the financially weaker member states.
  Fact 0.0: The European Central Bank had stepped up buying of member nations' debt.
  Fact 0.1: In response to the crisis of 2010, some proposals have surfaced for a collective European bond issue.
  Fact 0.2: The proposed collective European bond issue would allow the European Central Bank to purchase a European version of US Treasury bills.
  Fact 0.3: A collective guarantee of the member states' solvency would be necessary to make European sovereign debt assets more similar to a US Treasury.
  Fact 0.4: The German government has resisted this proposal.
  Fact 0.5: Other analyses indicate that 'the sickness of the euro' is due to the linkage between sovereign debt and failing national banking systems.
  Fact 0.6: If the European Central Bank were to deal directly with failing banking systems, sovereign debt would not look as leveraged relative to national income in the financially weaker member states.
Sentence 1: The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations, to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB beforehand.
  Fact 1.0: The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone.
  Fact 1.1: The basic tasks of the European Central Bank, as defined in Article 3 of its Statute, include defining and implementing the monetary policy for the Eurozone.
  Fact 1.2: The basic tasks of the European Central Bank include conducting foreign exchange operations.
  Fact 1.3: The basic tasks of the European Central Bank include taking care of the foreign reserves of the European System of Central Banks.
  Fact 1.4: The basic tasks of the European Central Bank include operating the financial market infrastructure under the TARGET2 payments system.
  Fact 1.5: The basic tasks of the European Central Bank include operating the technical platform (currently being developed) for settlement of securities in Europe, called TARGET2 Securities.
  Fact 1.6: The European Central Bank has, under Article 16 of its Statute, the exclusive right to authorise the issuance of euro banknotes.
  Fact 1.7: Member states can issue euro coins.
  Fact 1.8: The amount of euro coins that member states issue must be authorised by the European Central Bank beforehand.

Retrieved items:
<item 1>
Affirmative action in the United States
The controversy surrounding affirmative action's effectiveness is based on the idea of class inequality. Opponents of racial affirmative action argue that the
program actually benefits middle- and upper-class African Americans and Hispanic Americans at the expense of lower-class European Americans and Asian Americans.
This argument supports the idea of class-based affirmative action. America's poor is disproportionately made up of people of color, so class-based affirmative
action would disproportionately help people of color. This would eliminate the need for race-based affirmative action as well as reducing any disproportionate
benefits for middle- and upper-class people of color.
</item 1>

<item 2>
Block Drug
Block Drug Company was a pharmaceutical company based in Jersey City, New Jersey, United States, that specialized in dental care products. Its most popular
products included Polident denture cleanser, Poli-Grip denture adhesive, Dentu-Creme denture toothpaste, Nytol sleeping pill, Tegrin medicated shampoo for
psoriasis, Lava hand soaps (acquired from Procter & Gamble), Beano and Phazyme anti-gas products, Balmex diaper rash ointments, and Sensodyne desensitizing
toothpaste.
</item 2>

<item 3>
Low-Income Housing Tax Credit
The Low-Income Housing Tax Credit (LIHTC - often pronounced "lie-tech", Housing Credit) is a dollar-for-dollar tax credit in the United States for affordable
housing investments. It was created under the Tax Reform Act of 1986 (TRA86) and gives incentives for the utilization of private equity in the development of
affordable housing aimed at low-income Americans. LIHTC accounts for the majority (approximately 90%) of all affordable rental housing created in the United
States today. As the maximum rent that can be charged is based upon the Area Median Income ("AMI"), LIHTC housing remains unaffordable to many low-income (<30%
AMI) renters. The credits are also commonly called Section 42 credits in reference to the applicable section of the Internal Revenue Code. The tax credits are
more attractive than tax deductions as the "credits" provide a dollar-for-dollar reduction in a taxpayer's federal income tax, whereas a tax "deduction" only
provides a reduction in taxable income. The "passive loss rules" and similar tax changes made by TRA86 greatly reduced the value of tax credits and deductions
to individual taxpayers. Less than 10% of current credit expenditures are claimed by individual investors.
</item 3>

<item 4>
Through a Blue Lens
Through a Blue Lens is a Canadian documentary film produced by the National Film Board of Canada. The film follows interactions between police officers and drug
addicts and documents the extreme poverty and suffering many addicts endure.
</item 4>

<item 5>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 5>

<item 6>
Tanzania
United States President Barack Obama and key advisers introduced a series of regulatory proposals in June 2009. The proposals address consumer protection,
executive pay, bank financial cushions or capital requirements, expanded regulation of the shadow banking system and derivatives, and enhanced authority for the
Federal Reserve to safely wind-down systemically important institutions, among others. In January 2010, Obama proposed additional regulations limiting the
ability of banks to engage in proprietary trading. The proposals were dubbed "The Volcker Rule", in recognition of Paul Volcker, who has publicly argued for the
proposed changes.
</item 6>

<item 7>
Too Big to Fail (book)
Too Big to Fail: The Inside Story of How Wall Street and Washington Fought to Save the Financial System—and Themselves, also known as Too Big to Fail: Inside
the Battle to Save Wall Street, is a non-fiction book by Andrew Ross Sorkin chronicling the events of the 2008 financial crisis and the collapse of Lehman
Brothers from the point of view of Wall Street CEOs and US government regulators. The book was released on October 20, 2009 by Viking Press.
</item 7>

<item 8>
Gentiva Health Services
Gentiva Health Services is a provider of home health care, hospice and related services in the United States. Gentiva is based in Atlanta, Georgia. It is a
Fortune 1000 company with over $1.7 billion in annual revenue. Gentiva is a member of the S&P 600 index, developed by Standard & Poor's, featuring small
capitalization U.S.-based stocks.
</item 8>

<item 9>
Hyderabad
In 2013, the Bombay Stock Exchange (BSE) facility in Hyderabad was forecast to provide operations and transactions services to BSE-Mumbai by the end of 2014.
The growth of the financial services sector has helped Hyderabad evolve from a traditional manufacturing city to a cosmopolitan industrial service centre. Since
the 1990s, the growth of information technology (IT), IT-enabled services (ITES), insurance and financial institutions has expanded the service sector, and
these primary economic activities have boosted the ancillary sectors of trade and commerce, transport, storage, communication, real estate and retail.
</item 9>

<item 10>
Henry Haight
Henry Haight (1820–1869) was an American exchange banker and pioneer. He was the manager of the Banking House of Page, Bacon & Co. in San Francisco during the
California gold rush era.
</item 10>

<item 11>
DeSoto Bridge
After the collapse of the I-35W Mississippi River bridge in Minneapolis on August 1, 2007, Minnesota Governor Tim Pawlenty ordered the DeSoto Bridge and two
other bridges in Minnesota to be inspected. The three bridges have a design similar to that of the former I-35W bridge.
</item 11>

<item 12>
Capital Bars
Capital Bars plc (formerly known as Break for the Border Group plc) is an Irish leisure company based in Dublin. Its core business is the acquisition,
development and operation of bars, hotels and restaurants, all based in Dublin city centre. Brothers Desmond and Liam O'Dwyer control the company as Joint
Managing Directors. After acquiring Capital Bars in 2001, the O’Dwyers took the company private the following year.
</item 12>

<item 13>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 13>

<item 14>
Federal Reserve Board of Governors
The Board of Governors of the Federal Reserve System, commonly known as the Federal Reserve Board, is the main governing body of the Federal Reserve System. It
is charged with overseeing the Federal Reserve Banks and with helping implement monetary policy of the United States. Governors are appointed by the President
of the United States and confirmed by the Senate for staggered 14 - year terms.
</item 14>

<item 15>
Abraham & Straus
BULLET::::- 1900's - Federated Department Stores, Inc. was formed in 1900 as a holding company by several family-owned department stores, including Abraham &
Straus, F&R Lazarus & Co. (along with its Cincinnati-based subsidiary, Shillito's), and Filene's of Boston. Corporate offices established in Columbus, Ohio,
later moved to Cincinnati. In 1992, Federated Department Stores merges with Allied Stores Corporation. The A&S and Jordan Marsh divisions were consolidated,
forming the A&S/Jordan Marsh division, headquartered in Brooklyn, NY. Early in the new year, Macy's files for bankruptcy protection under Chapter 11. In 1994
the Federated Department Stores acquired the now bankrupt R.H. Macy & Company and combines Macy's, headquartered in New York City, with A&S/Jordan Marsh. In
1995, the name Abraham & Straus is dropped in favor of the more widely known name Macy's, and Macy's East is formed. Other A&S locations were converted to
Stern's.
</item 15>

<item 16>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 16>

<item 17>
Mission San Francisco de Asís
Mission San Francisco de Asís, or Mission Dolores, is the oldest surviving structure in San Francisco and the sixth religious settlement established as part of
the California chain of missions. The Mission was founded on October 9, 1776, by Lieutenant José Joaquin Moraga and Francisco Palóu (a companion of Junípero
Serra), both members of the de Anza Expedition, which had been charged with bringing Spanish settlers to Alta (upper) California, and evangelizing the local
Natives, the Ohlone. Some of the Mission's buildings have been turned into business including a print shop, and several saloons.
</item 17>

<item 18>
Challenge 21
Challenge 21 and Challenge 25 are part of a scheme in the United Kingdom, introduced by the British Beer and Pub Association (BBPA), with the intention of
preventing young people gaining access to age restricted products including cigarettes and alcoholic beverages. Under the scheme, customers attempting to buy
age - restricted products are asked to prove their age if in the retailer's opinion they look under 21 or 25, even though the minimum age to buy alcohol and
cigarettes in the UK is 18.
</item 18>

<item 19>
Ministry of Public Enterprises (West Bengal)
The Ministry of Public Enterprises of West Bengal is a Bengal government ministry. It is a ministry which mainly exercises administrative control over a large
number of undertakings in the State sector, so that a co-ordinated policy for their betterment could be implemented. At present 24 Enterprises are under the
administrative control of this department.
</item 19>

<item 20>
Second Bank of the United States
The Second Bank of the United States, located in Philadelphia, Pennsylvania, was the second federally authorized Hamiltonian national bank in the United States
during its 20-year charter from February 1816 to January 1836. The bank's formal name, according to section 9 of its charter as passed by Congress, was "The
President, Directors, and Company, of the Bank of the United States."
</item 20>

<item 21>
Money Monster
Flamboyant television financial expert Lee Gates is in the midst of the latest edition of his show, Money Monster. Less than 24 hours earlier, IBIS Clear
Capital's stock inexplicably cratered, apparently due to a glitch in a trading algorithm, costing investors $800 million. Lee planned to have IBIS CEO Walt
Camby appear for an interview about the crash, but Camby unexpectedly left for a business trip to Geneva.
</item 21>

<item 22>
Fort Deposit, Alabama
Fort Deposit is a town in Lowndes County, Alabama, United States. Since 1890, it has been the largest town in Lowndes County. At the 2010 census the population
was 1,344, up from 1,270 in 2000. It is part of the Montgomery Metropolitan Statistical Area.
</item 22>

<item 23>
Southeast Library
Southeast Library's building was designed by master architect Ralph Rapson and originally functioned as a credit union for university and state employees. It
opened as a library in 1967. The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December
29, 1966. It opened as the new Southeast Library on December 26, 1967.
</item 23>

<item 24>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 24>

<item 25>
McAfee
On January 4, 2006, the Securities and Exchange Commission filed suit against McAfee for overstating its 1998–2000 net revenue by US$622,000,000. Without
admitting any wrongdoing, McAfee simultaneously settled the complaint, and agreed to pay a $50 million penalty and rework its accounting practices. The fine was
for accounting fraud; known as channel stuffing that served to inflate their revenue to their investors.
</item 25>

<item 26>
Federal Reserve
The U.S. Congress established three key objectives for monetary policy in the Federal Reserve Act: maximizing employment, stabilizing prices, and moderating
long - term interest rates. The first two objectives are sometimes referred to as the Federal Reserve's dual mandate. Its duties have expanded over the years,
and currently also include supervising and regulating banks, maintaining the stability of the financial system, and providing financial services to depository
institutions, the U.S. government, and foreign official institutions. The Fed conducts research into the economy and provides numerous publications, such as the
Beige Book and the FRED database.
</item 26>

<item 27>
Western Air Defense Sector
The WADS is one of two Sectors responsible to the North American Aerospace Defense Command (NORAD) and the Continental NORAD Region for peacetime air
sovereignty, strategic air defense, and airborne counter-drug operations in the continental United States. The other sector is the Eastern Air Defense Sector
(EADS). There was a third Sector, the Southeast Air Defense Sector, located at Tyndall Air Force Base in Florida; but it was closed in 2006.
</item 27>

<item 28>
Chile
The Central Bank of Chile in Santiago serves as the central bank for the country. The Chilean currency is the Chilean peso (CLP). Chile is one of South
America's most stable and prosperous nations, leading Latin American nations in human development, competitiveness, income per capita, globalization, economic
freedom, and low perception of corruption. Since July 2013, Chile is considered by the World Bank as a ``high - income economy ''.
</item 28>

<item 29>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 29>

<item 30>
Tanzania
Countrywide, sued by California Attorney General Jerry Brown for "unfair business practices" and "false advertising" was making high cost mortgages "to
homeowners with weak credit, adjustable rate mortgages (ARMs) that allowed homeowners to make interest-only payments". When housing prices decreased, homeowners
in ARMs then had little incentive to pay their monthly payments, since their home equity had disappeared. This caused Countrywide's financial condition to
deteriorate, ultimately resulting in a decision by the Office of Thrift Supervision to seize the lender.
</item 30>

<item 31>
Graubündner Kantonalbank
The Graubundner Kantonalbank (known as Banca Cantonal Grigione in Italian) is a Swiss cantonal bank which is part of the 24 cantonal banks serving Switzerland's
26 cantons. The headquarters are located in Chur, and there are 67 branches around Graubünden.
</item 31>

<item 32>
Qingjian Group
In the Philippines, Qingjian has performed construction work funded by the Millennium Challenge Corporation, a US government foreign aid agency. It has won two
of four construction contract packages under the Millennium Challenge Corporation's road building program. As a joint venture with Mac Builders,it won contract
package 3 worth P2.46 to rehabilitate 64.58 kilometers of road from San Julian to Balangkayan in Eastern Samar and rehabilitate 17 bridges. Later on, Qingjian
was awarded in 2013, contract package 2 worth P2.5 billion for the rehabilitation of a 63.68-kilometer road in Eastern Samar.
</item 32>

<item 33>
Tanzania
The U.S. Senate passed a reform bill in May 2010, following the House which passed a bill in December 2009. These bills must now be reconciled. The New York
Times provided a comparative summary of the features of the two bills, which address to varying extent the principles enumerated by the Obama administration.
For instance, the Volcker Rule against proprietary trading is not part of the legislation, though in the Senate bill regulators have the discretion but not the
obligation to prohibit these trades.
</item 33>

<item 34>
Christian Aid
Christian Aid's essential belief is summed up in the statement ``We believe in life before death '', often used alongside the Christian Aid logo. Christian Aid
states it works where the need is greatest, regardless of religion, nationality or race. One of its other messages is`` Poverty Over'', represented by the word
``Over ''highlighted within the word`` Poverty''. It works with 570 local partner organisations in 45 countries around the world to help the world's poorest
communities. It is a major member of the Stop Climate Chaos, The Fairtrade Foundation and Trade Justice Movement campaigns. Christian Aid's headquarters are in
London and it has regional teams across the UK and Ireland. Christian Aid also organises the UK's largest door - to - door collection, Christian Aid Week, which
takes place in May each year.
</item 34>

<item 35>
Poor People's Campaign
The SCLC announced the campaign on December 4, 1967. King delivered a speech which identified ``a kind of social insanity which could lead to national ruin.
''In January 1968, the SCLC created and distributed an`` Economic Fact Sheet'' with statistics explaining why the campaign was necessary. King avoided providing
specific details about the campaign and attempted to redirect media attention to the values at stake. The Poor People's Campaign held firm to the movement's
commitment to non-violence. ``We are custodians of the philosophy of non-violence, ''said King at a press conference.`` And it has worked''. King originally
wanted the Poor People's Campaign to start in Quitman County, Mississippi because of the intense and visible economic disparity there.
</item 35>

<item 36>
Marshall Plan
The Marshall Plan (officially the European Recovery Program, ERP) was an American initiative to aid Western Europe, in which the United States gave over $12
billion (nearly $100 billion in 2016 US dollars) in economic assistance to help rebuild Western European economies after the end of World War II. The plan was
in operation for four years beginning on April 3, 1948. The goals of the United States were to rebuild war - torn regions, remove trade barriers, modernize
industry, improve European prosperity, and prevent the spread of Communism. The Marshall Plan required a lessening of interstate barriers, a dropping of many
regulations, and encouraged an increase in productivity, trade union membership, as well as the adoption of modern business procedures.
</item 36>

<item 37>
Caribbean and Central America Action
Caribbean and Central American Action is a 501(c)3 non-profit organization which has hosted the annual Miami Conference on the Caribbean & Central America for
the past 33 years.
</item 37>

<item 38>
University of Notre Dame
It also operates facilities in Chicago and Cincinnati for its executive MBA program. Additionally, the Alliance for Catholic Education program offers a Master
of Education program where students study at the university during the summer and teach in Catholic elementary schools, middle schools, and high schools across
the Southern United States for two school years.
</item 38>

<item 39>
Insurance in the United Kingdom
Insurance in the United Kingdom, particularly long - term insurance, is divided into different categories. The categorisation is currently set out in sections
333B, and 431B to 431F of the Income and Corporation Taxes Act 1988 (ICTA) with each category of business given a different tax treatment. The Chartered
Insurance Institute is a prominent professional group first chartered in 1913 The Financial Services Authority was formed in 2001 as the regulator. In 2013 the
Financial Services Authority was dissolved and financial regulation was instead placed with the Financial Conduct Authority and Prudential Regulation Authority.
</item 39>

<item 40>
Philabundance
Philabundance is a non-profit food bank that serves the Philadelphia and Delaware Valley region of Pennsylvania, United States. It is the largest such
organization in the region.
</item 40>

<item 41>
Subsidiary alliance
It was framed by Lord Wellesley, British Governor - General in India from 1798 to 1805. Early in his governorship, Wellesley adopted a policy of
non-intervention in the princely states, but he later adopted the policy of forming subsidiary alliances, which played a major role in the expansion of British
rule in India.
</item 41>

<item 42>
Affirmative action in the United States
UCLA professor Richard H. Sander published an article in the November 2004 issue of the Stanford Law Review that questioned the effectiveness of racial
preferences in law schools. He noted that, prior to his article, there had been no comprehensive study on the effects of affirmative action. The article
presents a study that shows that half of all black law students rank near the bottom of their class after the first year of law school and that black law
students are more likely to drop out of law school and to fail the bar exam. The article offers a tentative estimate that the production of new black lawyers in
the United States would grow by eight percent if affirmative action programs at all law schools were ended. Less qualified black students would attend less
prestigious schools where they would be more closely matched in abilities with their classmates and thus perform relatively better. Sander helped to develop a
socioeconomically-based affirmative action plan for the UCLA School of Law after the passage of Proposition 209 in 1996, which prohibited the use of racial
preferences by public universities in California. This change occurred after studies showed that the graduation rate of blacks at UCLA was 41%, compared to 73%
for whites.
</item 42>

<item 43>
History of health care reform in the United States
After the Civil War, the federal government established the first system of medical care in the South, known as the Freedmen's Bureau. The government
constructed 40 hospitals, employed over 120 physicians, and treated well over one million sick and dying former slaves. The hospitals were short lived, lasting
from 1865 to 1870. Freedmen's Hospital in Washington, DC remained in operation until the late nineteenth century, when it became part of Howard University.
</item 43>

<item 44>
Political corruption
Snyder and Strömberg found "that a poor fit between newspaper markets and political districts reduces press coverage of politics. ... Congressmen who are less
covered by the local press work less for their constituencies: they are less likely to stand witness before congressional hearings ... . Federal spending is
lower in areas where there is less press coverage of the local members of congress." Schulhofer-Wohl and Garrido found that the year after the Cincinnati Post
closed in 2007, "fewer candidates ran for municipal office in the Kentucky suburbs most reliant on the Post, incumbents became more likely to win reelection,
and voter turnout and campaign spending fell.
</item 44>

<item 45>
Police
In the American Old West, policing was often of very poor quality.[citation needed] The Army often provided some policing alongside poorly resourced sheriffs
and temporarily organized posses.[citation needed] Public organizations were supplemented by private contractors, notably the Pinkerton National Detective
Agency, which was hired by individuals, businessmen, local governments and the federal government. At its height, the Pinkerton Agency's numbers exceeded those
of the United States Army.[citation needed]
</item 45>

<item 46>
Student loans in the United States
United States Government - backed student loans were first offered in 1958 under the National Defense Education Act (NDEA), and were only available to select
categories of students, such as those studying toward engineering, science, or education degrees. The student loan program, along with other parts of the Act,
which subsidized college professor training, was established in response to the Soviet Union's launch of the Sputnik satellite, and a widespread perception that
the United States was falling behind in science and technology, in the middle of the Cold War. Student loans were extended more broadly in the 1960s under the
Higher Education Act of 1965, with the goal of encouraging greater social mobility and equality of opportunity.
</item 46>

<item 47>
National debt of the United States
As of September 2014, foreigners owned $6.06 trillion of U.S. debt, or approximately 47% of the debt held by the public of $12.8 trillion and 34% of the total
debt of $17.8 trillion. As of 2018, the largest holders were China, Japan, Ireland, and Brazil.
</item 47>

<item 48>
Tanzania
In a June 2008 speech, President and CEO of the New York Federal Reserve Bank Timothy Geithner—who in 2009 became Secretary of the United States Treasury—placed
significant blame for the freezing of credit markets on a "run" on the entities in the "parallel" banking system, also called the shadow banking system. These
entities became critical to the credit markets underpinning the financial system, but were not subject to the same regulatory controls. Further, these entities
were vulnerable because of maturity mismatch, meaning that they borrowed short-term in liquid markets to purchase long-term, illiquid and risky assets. This
meant that disruptions in credit markets would make them subject to rapid deleveraging, selling their long-term assets at depressed prices. He described the
significance of these entities:
</item 48>

<item 49>
British Empire
The Caribbean initially provided England's most important and lucrative colonies, but not before several attempts at colonisation failed. An attempt to
establish a colony in Guiana in 1604 lasted only two years, and failed in its main objective to find gold deposits. Colonies in St Lucia (1605) and Grenada
(1609) also rapidly folded, but settlements were successfully established in St. Kitts (1624), Barbados (1627) and Nevis (1628). The colonies soon adopted the
system of sugar plantations successfully used by the Portuguese in Brazil, which depended on slave labour, and—at first—Dutch ships, to sell the slaves and buy
the sugar. To ensure that the increasingly healthy profits of this trade remained in English hands, Parliament decreed in 1651 that only English ships would be
able to ply their trade in English colonies. This led to hostilities with the United Dutch Provinces—a series of Anglo-Dutch Wars—which would eventually
strengthen England's position in the Americas at the expense of the Dutch. In 1655, England annexed the island of Jamaica from the Spanish, and in 1666
succeeded in colonising the Bahamas.
</item 49>

<item 50>
North British and Mercantile Insurance
The North British and Mercantile Insurance Company was a British-based company founded in 1809 in Edinburgh and absorbed as a subsidiary of the Commercial Union
in 1959. The company was also known as the North British Insurance Company, North British Fire Office and North British Fire Insurance Company.
</item 50>

<item 51>
Dell
Dell announced a change campaign called "Dell 2.0," reducing the number of employees and diversifying the company's products. While chairman of the board after
relinquishing his CEO position, Michael Dell still had significant input in the company during Rollins' years as CEO. With the return of Michael Dell as CEO,
the company saw immediate changes in operations, the exodus of many senior vice-presidents and new personnel brought in from outside the company. Michael Dell
announced a number of initiatives and plans (part of the "Dell 2.0" initiative) to improve the company's financial performance. These include elimination of
2006 bonuses for employees with some discretionary awards, reduction in the number of managers reporting directly to Michael Dell from 20 to 12, and reduction
of "bureaucracy". Jim Schneider retired as CFO and was replaced by Donald Carty, as the company came under an SEC probe for its accounting practices.
</item 51>

<item 52>
Financial position of the United States
The financial position of the United States includes assets of at least $269.6 trillion (1576% of GDP) and debts of $145.8 trillion (852% of GDP) to produce a
net worth of at least $123.8 trillion (723% of GDP) as of Q1 2014.
</item 52>

<item 53>
Save Italy
Save Italy is the name of the economic recovery plan Italian Prime Minister Mario Monti. The package of fiscal adjustments is worth €30 billion ($40 billion)
over three years, and includes tax increases, pension cuts, stronger protection against tax evasion, and an increase in the retirement age. The reform package
is meant to reduce debt, balance the budget and increase investor confidence.
</item 53>

<item 54>
Middle Ages
Jewish communities were expelled from England in 1290 and from France in 1306. Although some were allowed back into France, most were not, and many Jews
emigrated eastwards, settling in Poland and Hungary. The Jews were expelled from Spain in 1492, and dispersed to Turkey, France, Italy, and Holland. The rise of
banking in Italy during the 13th century continued throughout the 14th century, fuelled partly by the increasing warfare of the period and the needs of the
papacy to move money between kingdoms. Many banking firms loaned money to royalty, at great risk, as some were bankrupted when kings defaulted on their
loans.[AE]
</item 54>

<item 55>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 55>

<item 56>
Garden State Life Insurance Company
Garden State Life Insurance Company is a small direct life insurance company located in League City, Texas. It is a wholly owned subsidiary of the Galveston,
Texas based American National Insurance Company.
</item 56>

<item 57>
Bank of England
In 1998, it became an independent public organisation, wholly owned by the Treasury Solicitor on behalf of the government, with independence in setting monetary
policy.
</item 57>

<item 58>
United Nations Security Council Resolution 862
United Nations Security Council resolution 862, adopted unanimously on 31 August 1993, after recalling resolutions 841 (1993), 861 (1993) and an agreement
between the President of Haiti and the Commander-in-Chief of the Armed Forces of Haiti, the Council reaffirmed the international community's commitment to a
solution in Haiti and discussed the establishment of a new police force in Haiti under a proposed United Nations Mission in Haiti (UNMIH).
</item 58>

<item 59>
European Central Bank
However, if the debt rescheduling causes losses on loans held by European banks, it weakens the private banking system, which then puts pressure on the central
bank to come to the aid of those banks. Private-sector bond holders are an integral part of the public and private banking system. Another possible response is
for wealthy member countries to guarantee or purchase the debt of countries that have defaulted or are likely to default. This alternative requires that the tax
revenues and credit of the wealthy member countries be used to refinance the previous borrowing of the weaker member countries, and is politically
controversial.
</item 59>

<item 60>
Mission Nuestra Señora de la Soledad
Mission Nuestra Señora de la Soledad, known colloquially as the Soledad Mission or Mission Soledad, is a Spanish mission located near the present - day town of
Soledad, California. The mission was founded by the Franciscan order on October 9, 1791 to convert the Native Americans living in the area to Catholicism. It
was the thirteenth of California's Spanish missions, and is named for Mary, Our Lady of Solitude. The town of Soledad is named for the mission.
</item 60>

<item 61>
Late Middle Ages
In the late 13th and early 14th centuries, a process took place – primarily in Italy but partly also in the Empire – that historians have termed a 'commercial
revolution'. Among the innovations of the period were new forms of partnership and the issuing of insurance, both of which contributed to reducing the risk of
commercial ventures; the bill of exchange and other forms of credit that circumvented the canonical laws for gentiles against usury, and eliminated the dangers
of carrying bullion; and new forms of accounting, in particular double-entry bookkeeping, which allowed for better oversight and accuracy.
</item 61>

<item 62>
European Central Bank
From late 2009 a handful of mainly southern eurozone member states started being unable to repay their national Euro-denominated government debt or to finance
the bail-out of troubled financial sectors under their national supervision without the assistance of third parties. This so-called European debt crisis began
after Greece's new elected government stopped masking its true indebtedness and budget deficit and openly communicated the imminent danger of a Greek sovereign
default. Seeing a sovereign default in the eurozone as a shock, the general public, international and European institutions, and the financial community started
to intensively reassess the economic situation and creditworthiness of eurozone states. Those eurozone states being assessed as not financially sustainable
enough on their current path, faced waves of credit rating downgrades and rising borrowing costs including increasing interest rate spreads. As a consequence,
the ability of these states to borrow new money to further finance their budget deficits or to refinance existing unsustainable debt levels was strongly
reduced.
</item 62>

<item 63>
Debt-to-GDP ratio
In 2016, United States public debt - to - GDP ratio was at 104.8%. The level of public debt in Japan 2013 was 243.2% of GDP, in China 22.4% and in India 66.7%,
according to the IMF, while the public debt - to - GDP ratio at the end of the 2nd quarter of 2016 was at 70.1% of GDP in Germany, 89.1% in the United Kingdom,
98.2% in France and 135.5% in Italy, according to Eurostat.
</item 63>

<item 64>
McAfee's Benchmark
McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky. The
full name of the brand that appears on the bottle is "McAfee's Benchmark Old No. 8 Brand" (with "Benchmark" rendered in much larger letters than the rest). The
primary brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon aged "at least 36 months" according to its label.
</item 64>

<item 65>
Tanzania
IndyMac reported that during April 2008, Moody's and Standard & Poor's downgraded the ratings on a significant number of Mortgage-backed security (MBS) bonds
including $160 million of those issued by IndyMac and which the bank retained in its MBS portfolio. IndyMac concluded that these downgrades would have
negatively impacted the Company's risk-based capital ratio as of June 30, 2008. Had these lowered ratings been in effect at March 31, 2008, IndyMac concluded
that the bank's capital ratio would have been 9.27% total risk-based. IndyMac warned that if its regulators found its capital position to have fallen below
"well capitalized" (minimum 10% risk-based capital ratio) to "adequately capitalized" (8–10% risk-based capital ratio) the bank might no longer be able to use
brokered deposits as a source of funds.
</item 65>

<item 66>
European Central Bank
The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The
basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations,
to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments
system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its
Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB
beforehand.
</item 66>

<item 67>
History of the United States public debt
Debt held by the public was $15.05 billion or 16.5% of GDP in 1930. When Franklin D. Roosevelt took office in 1933, the public debt was almost $20 billion, 20%
of GDP. Decreased tax revenues and spending on social programs during the Great Depression increased the debt and by 1936, the public debt had increased to
$33.7 billion, approximately 40% of GDP. During its first term, the Roosevelt administration ran large annual deficits of between 2 and 5% of GDP. By 1939, the
debt held by the public had increased to $39.65 billion or 43% of GDP. The buildup and involvement in World War II during the presidencies of F.D. Roosevelt and
Harry S. Truman led to the largest increase in public debt. Public debt rose over 100% of GDP to pay for the mobilization before and during the war. Public debt
was $251.43 billion or 112% of GDP at the conclusion of the war in 1945 and was $260 billion in 1950.
</item 67>

<item 68>
Bank of America Home Loans
Bank of America Home Loans is the mortgage unit of Bank of America. In 2008, Bank of America purchased the failing Countrywide Financial for $4.1 billion. In
2006, Countrywide financed 20% of all mortgages in the United States, at a value of about 3.5% of United States GDP, a proportion greater than any other single
mortgage lender.
</item 68>

<item 69>
Bold Venture
Bold Venture was a syndicated radio series starring Humphrey Bogart and Lauren Bacall that aired from 1951 to 1952. Morton Fine and David Friedkin scripted the
taped series for Bogart's Santana Productions.
</item 69>

<item 70>
Imperialism
Britain's imperialist ambitions can be seen as early as the sixteenth century. In 1599 the British East India Company was established and was chartered by Queen
Elizabeth in the following year. With the establishment of trading posts in India, the British were able to maintain strength relative to others empires such as
the Portuguese who already had set up trading posts in India. In 1767 political activity caused exploitation of the East India Company causing the plundering of
the local economy, almost bringing the company into bankruptcy.
</item 70>

<item 71>
Cyprus Popular Bank
She tendered her resignation due to disagreements, with the Governor of the Central Bank of Cyprus and the Central Bank Board members, who amended the lawyers
of the legacy entity, without consulting her. Veteran banker Chris Pavlou who is an expert in Treasury and risk management took over as Special Administrator of
the legacy entity in April 2015 until December 2016. The legacy entity is pursuing legal action against former major shareholder Marfin Investment Group.
</item 71>

<item 72>
Short Change
Short Change is a consumer affairs programme for children, broadcast on BBC One and later also the CBBC Channel. It is essentially a version of the prime-time
show "Watchdog" except that it is aimed at children. The show was first aired on 20 February 1994. It had 13 series; the last episode was broadcast on 9 July
2005.
</item 72>

<item 73>
European Central Bank
Although the ECB is governed by European law directly and thus not by corporate law applying to private law companies, its set-up resembles that of a
corporation in the sense that the ECB has shareholders and stock capital. Its capital is five billion euros which is held by the national central banks of the
member states as shareholders. The initial capital allocation key was determined in 1998 on the basis of the states' population and GDP, but the key is
adjustable. Shares in the ECB are not transferable and cannot be used as collateral.
</item 73>

<item 74>
Standard Insurance Company
Standard Insurance Company, also branded as The Standard, is an American insurance and financial company which is a subsidiary of StanCorp Financial Group,
headquartered in Portland, Oregon. On July 23, 2015, Meiji Yasuda, a Japanese mutual insurance group, made an offer to purchase Stancorp Financial for $5
billion. The transaction was completed in the first quarter of 2016.
</item 74>

<item 75>
First Battle of Mesilla
Following the secession of Texas in February 1861 and its joining the Confederacy, a battalion of the 2nd Texas Mounted Rifles under Lieutenant Colonel John R.
Baylor was sent to occupy the series of forts along the western Texas frontier which had been abandoned by the Union Army. Baylor's orders from the Department
of Texas commander, Colonel Earl Van Dorn, allowed him to advance into New Mexico in order to attack the Union forts along the Rio Grande if he thought the
situation called for such measures. Convinced that the Union force at Fort Fillmore would soon attack, Baylor decided to take the initiative and launch an
attack of his own.
</item 75>

<item 76>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 76>

<item 77>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 77>

<item 78>
RBC Bank
On June 19, 2011, PNC Financial Services agreed to buy RBC Bank USA from Royal Bank of Canada for $3.45 billion. The sale of RBC Bank closed in March 2012. Upon
acquisition, all RBC Bank branches were rebranded as PNC branches and the RBC Bank brand became dormant for US customers.
</item 78>

<item 79>
Statutory liquidity ratio
The SLR is commonly used to control inflation and fuel growth, by increasing or decreasing it respectively. This counter acts by decreasing or increasing the
money supply in the system respectively. Indian banks' holdings of government securities are now close to the statutory minimum that banks are required to hold
to comply with existing regulation. When measured in rupees, such holdings decreased for the first time in a little less than 40 years (since the
nationalisation of banks in 1969) in 2005 -- 06. currently it is 20 percent.
</item 79>

<item 80>
Boston
Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe
by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by
Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston
has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and
Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214
cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major
cities.
</item 80>

<item 81>
New York City
New York grew in importance as a trading port while under British rule in the early 1700s. It also became a center of slavery, with 42% of households holding
slaves by 1730, more than any other city other than Charleston, South Carolina. Most slaveholders held a few or several domestic slaves, but others hired them
out to work at labor. Slavery became integrally tied to New York's economy through the labor of slaves throughout the port, and the banks and shipping tied to
the South. Discovery of the African Burying Ground in the 1990s, during construction of a new federal courthouse near Foley Square, revealed that tens of
thousands of Africans had been buried in the area in the colonial years.
</item 81>

<item 82>
Camp Defiance
The new camp, named Camp Defiance, was established December 17. Camp Defiance was located on the south side of Mine Creek and just barely inside the Kansas
border.
</item 82>

<item 83>
Banknotes of the pound sterling
In 2012 Northern Bank adopted the name of its Copenhagen - based parent company Danske Bank Group and rebranded its retail banking operation. In June 2013 the
bank issued a new series of £10 and £20 notes bearing the new brand name; at the same time it also announced that it would cease production of £50 and £100
notes. Older notes bearing the Northern Bank name will continue in circulation for some time as they are gradually withdrawn, and remain acceptable forms of
payment. In spite of the Danish name on the new notes, banknotes issued by Danske Bank are sterling notes and should not be confused with banknotes of the
Danish krone issued by the Danmarks Nationalbank, Denmark's central bank.
</item 83>

<item 84>
United Nations Security Council Resolution 1353
United Nations Security Council resolution 1353, adopted unanimously on 13 June 2001, after recalling resolutions 1318 (2000) and 1327 (2000), the Council
agreed on proposals to strengthen the relationship of the United Nations with troop-contributing countries and the Secretariat in peacekeeping operations.
</item 84>

<item 85>
Solidarity tax on wealth
The solidarity tax on wealth ( or ISF) was an annual direct wealth tax on those in France having assets in excess of €1,300,000 (since 2011). It was one of the
Socialist Party's 1981 electoral program's measures, 110 Propositions for France. First named IGF ("Impôt sur les Grandes Fortunes"), it was abolished in 1986
by Jacques Chirac's right-wing government, but re-established in 1988 as ISF in slightly different terms after François Mitterrand's re-election.
</item 85>

<item 86>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 86>

<item 87>
Eswatini
The considerable spending did not lead to more growth and did not benefit the poor. Much of the increased spending has gone to current expenditures related to
wages, transfers, and subsidies. The wage bill today constitutes over 15% of GDP and 55% of total public spending; these are some of the highest levels on the
African continent. The recent rapid growth in SACU revenues has, however, reversed the fiscal situation, and a sizeable surplus was recorded since 2006. SACU
revenues today account for over 60% of total government revenues. On the positive side, the external debt burden has declined markedly over the last 20 years,
and domestic debt is almost negligible; external debt as a percent of GDP was less than 20% in 2006.
</item 87>

<item 88>
United Nations Population Fund
In America, nonprofit organizations like Friends of UNFPA (formerly Americans for UNFPA) worked to compensate for the loss of United States federal funding by
raising private donations.
</item 88>

<item 89>
RBC Bank
RBC Bank is the trading name of RBC Bank (Georgia), N.A., the United States-based retail banking division of the Royal Bank of Canada (RBC) which is targeted
toward Canadian snowbirds, expatriates, and frequent tourists.
</item 89>

<item 90>
Slavery in the British and French Caribbean
William Wilberforce's Slave Trade Act 1807 abolished the slave trade in the British Empire. It was not until the Slavery Abolition Act 1833 that the institution
finally was abolished, but on a gradual basis. Since slave owners in the various colonies (not only the Caribbean) were losing their unpaid labourers, the
government set aside £20 million for compensation but it did not offer the former slaves reparations.
</item 90>

<item 91>
RCBC Plaza
The RCBC Plaza was designed by international architectural firm Skidmore, Owings & Merrill, LLP, in cooperation with local architectural firm W.V. Coscolluela &
Associates. The structural design was provided by international engineering company Skilling Ward Magnusson Barkshire in cooperation with local engineering
company R.S. Caparros Associates & Company. Project management services was provided by Bovis Lend Lease, while construction management works were provided by
Pacific Orient Consultants & Management, Inc. The Main Contractor was ECW Joint Venture consisting of EEI Corporation (Philippines), Concrete Constructions
(Australia) and Walter Bau (Germany). The superstructure construction works were self performed by ECW JV. EEI Corporation is also a part of the Yuchengco Group
of Companies.
</item 91>

<item 92>
European Central Bank
The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and
administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the
world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital
stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in
Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former
managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction
of the new headquarters.
</item 92>

<item 93>
History of United States debt ceiling
The history of United States debt ceiling deals with movements in the United States debt ceiling since it was created in 1917. Management of the United States
public debt is an important part of the macroeconomics of the United States economy and finance system, and the debt ceiling is a limitation on the federal
government's ability to manage the economy and finance system. The debt ceiling is also a limitation on the federal government's ability to finance government
operations, and the failure of Congress to authorise an increase in the debt ceiling has resulted in crises, especially in recent years. The debt ceiling has
been suspended since October 30, 2015.
</item 93>

<item 94>
Cyprus Popular Bank
Cyprus Popular Bank (from 2006 to 2011 known as Marfin Popular Bank) was the second largest banking group in Cyprus behind the Bank of Cyprus until it was
'shuttered' in March 2013 and split into two parts. The 'good' Cypriot part was merged into the Bank of Cyprus (including insured deposits under 100,000 Euro)
and the 'bad' part or legacy entity holds all the overseas operations as well as uninsured deposits above 100,000 Euro, old shares and bonds. The uninsured
depositors were subject to a bail-in and became the new shareholders of the legacy entity. As at May 2017, the legacy entity is one of the largest shareholders
of Bank of Cyprus with 4.8% but does not hold a board seat. All the overseas operations, of the now defunct Cyprus Popular Bank, are also held by the legacy
entity, until they are sold by the Special Administrator, at first Ms Andri Antoniadou, who ran the legacy entity for two years, from March 2013 until 3 March
2015.
</item 94>

<item 95>
Reserve Bank of India
The Reserve Bank of India (RBI) is India's central banking institution, which controls the monetary policy of the Indian rupee. It commenced its operations on 1
April 1935 during the British Rule in accordance with the provisions of the Reserve Bank of India Act, 1934. The original share capital was divided into shares
of 100 each fully paid, which were initially owned entirely by private shareholders. Following India's independence on 15 August 1947, the RBI was nationalised
on 1 January 1949.
</item 95>

<item 96>
Central Library (Kansas City, Missouri)
The Central Library is the main library of the Kansas City Public Library system, which is located in the Library District of Downtown Kansas City, Missouri,
United States. It is situated at 14 West 10th Street, at the corner of West 10th Street and Baltimore Avenue, across Baltimore Avenue from the Kansas City Club
and up from the New York Life Building. It contains the administration of Kansas City's library system.
</item 96>

<item 97>
European Central Bank
The European Central Bank had stepped up the buying of member nations debt. In response to the crisis of 2010, some proposals have surfaced for a collective
European bond issue that would allow the central bank to purchase a European version of US Treasury bills. To make European sovereign debt assets more similar
to a US Treasury, a collective guarantee of the member states' solvency would be necessary.[b] But the German government has resisted this proposal, and other
analyses indicate that "the sickness of the euro" is due to the linkage between sovereign debt and failing national banking systems. If the European central
bank were to deal directly with failing banking systems sovereign debt would not look as leveraged relative to national income in the financially weaker member
states.
</item 97>

<item 98>
Spanish missions in California
The Spanish missions in California comprise a series of 21 religious outposts or missions established between 1769 and 1833 in today's U.S. State of California.
Founded by Catholic priests of the Franciscan order to evangelize the Native Americans, the missions led to the creation of the New Spain province of Alta
California and were part of the expansion of the Spanish Empire into the most northern and western parts of Spanish North America.
</item 98>

<item 99>
Better Living TV Theater
Better Living TV Theater was an early American television program originally broadcast on ABC and later on the now defunct DuMont Television Network. The
documentary series, featuring moderator Fischer Black, ran from 1953 to 1954. The ABC version was a summer replacement series which aired on Sunday afternoons.
The final ABC broadcast occurred on August 16, 1953.
</item 99>

<item 100>
Brian Moynihan
Brian Thomas Moynihan (born October 19, 1959) is an American lawyer, businessman and the chairman and CEO of Bank of America. He joined the board of directors,
following his promotion to president and CEO in 2010.
</item 100>
=== END ITEM id=41b4f78d7140181a ===
