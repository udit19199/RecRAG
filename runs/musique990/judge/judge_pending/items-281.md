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

=== ITEM id=7672e8538018a6c5 ===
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
McAfee
On January 4, 2006, the Securities and Exchange Commission filed suit against McAfee for overstating its 1998–2000 net revenue by US$622,000,000. Without
admitting any wrongdoing, McAfee simultaneously settled the complaint, and agreed to pay a $50 million penalty and rework its accounting practices. The fine was
for accounting fraud; known as channel stuffing that served to inflate their revenue to their investors.
</item 1>

<item 2>
Tanzania
The U.S. Senate passed a reform bill in May 2010, following the House which passed a bill in December 2009. These bills must now be reconciled. The New York
Times provided a comparative summary of the features of the two bills, which address to varying extent the principles enumerated by the Obama administration.
For instance, the Volcker Rule against proprietary trading is not part of the legislation, though in the Senate bill regulators have the discretion but not the
obligation to prohibit these trades.
</item 2>

<item 3>
History of the United States public debt
Debt held by the public was $15.05 billion or 16.5% of GDP in 1930. When Franklin D. Roosevelt took office in 1933, the public debt was almost $20 billion, 20%
of GDP. Decreased tax revenues and spending on social programs during the Great Depression increased the debt and by 1936, the public debt had increased to
$33.7 billion, approximately 40% of GDP. During its first term, the Roosevelt administration ran large annual deficits of between 2 and 5% of GDP. By 1939, the
debt held by the public had increased to $39.65 billion or 43% of GDP. The buildup and involvement in World War II during the presidencies of F.D. Roosevelt and
Harry S. Truman led to the largest increase in public debt. Public debt rose over 100% of GDP to pay for the mobilization before and during the war. Public debt
was $251.43 billion or 112% of GDP at the conclusion of the war in 1945 and was $260 billion in 1950.
</item 3>

<item 4>
European Central Bank
The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and
administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the
world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital
stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in
Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former
managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction
of the new headquarters.
</item 4>

<item 5>
Reserve Bank of India
The Reserve Bank of India (RBI) is India's central banking institution, which controls the monetary policy of the Indian rupee. It commenced its operations on 1
April 1935 during the British Rule in accordance with the provisions of the Reserve Bank of India Act, 1934. The original share capital was divided into shares
of 100 each fully paid, which were initially owned entirely by private shareholders. Following India's independence on 15 August 1947, the RBI was nationalised
on 1 January 1949.
</item 5>

<item 6>
Student loans in the United States
United States Government - backed student loans were first offered in 1958 under the National Defense Education Act (NDEA), and were only available to select
categories of students, such as those studying toward engineering, science, or education degrees. The student loan program, along with other parts of the Act,
which subsidized college professor training, was established in response to the Soviet Union's launch of the Sputnik satellite, and a widespread perception that
the United States was falling behind in science and technology, in the middle of the Cold War. Student loans were extended more broadly in the 1960s under the
Higher Education Act of 1965, with the goal of encouraging greater social mobility and equality of opportunity.
</item 6>

<item 7>
Abraham & Straus
BULLET::::- 1900's - Federated Department Stores, Inc. was formed in 1900 as a holding company by several family-owned department stores, including Abraham &
Straus, F&R Lazarus & Co. (along with its Cincinnati-based subsidiary, Shillito's), and Filene's of Boston. Corporate offices established in Columbus, Ohio,
later moved to Cincinnati. In 1992, Federated Department Stores merges with Allied Stores Corporation. The A&S and Jordan Marsh divisions were consolidated,
forming the A&S/Jordan Marsh division, headquartered in Brooklyn, NY. Early in the new year, Macy's files for bankruptcy protection under Chapter 11. In 1994
the Federated Department Stores acquired the now bankrupt R.H. Macy & Company and combines Macy's, headquartered in New York City, with A&S/Jordan Marsh. In
1995, the name Abraham & Straus is dropped in favor of the more widely known name Macy's, and Macy's East is formed. Other A&S locations were converted to
Stern's.
</item 7>

<item 8>
Dell
Dell announced a change campaign called "Dell 2.0," reducing the number of employees and diversifying the company's products. While chairman of the board after
relinquishing his CEO position, Michael Dell still had significant input in the company during Rollins' years as CEO. With the return of Michael Dell as CEO,
the company saw immediate changes in operations, the exodus of many senior vice-presidents and new personnel brought in from outside the company. Michael Dell
announced a number of initiatives and plans (part of the "Dell 2.0" initiative) to improve the company's financial performance. These include elimination of
2006 bonuses for employees with some discretionary awards, reduction in the number of managers reporting directly to Michael Dell from 20 to 12, and reduction
of "bureaucracy". Jim Schneider retired as CFO and was replaced by Donald Carty, as the company came under an SEC probe for its accounting practices.
</item 8>

<item 9>
Federal Reserve
The U.S. Congress established three key objectives for monetary policy in the Federal Reserve Act: maximizing employment, stabilizing prices, and moderating
long - term interest rates. The first two objectives are sometimes referred to as the Federal Reserve's dual mandate. Its duties have expanded over the years,
and currently also include supervising and regulating banks, maintaining the stability of the financial system, and providing financial services to depository
institutions, the U.S. government, and foreign official institutions. The Fed conducts research into the economy and provides numerous publications, such as the
Beige Book and the FRED database.
</item 9>

<item 10>
Brian Moynihan
Brian Thomas Moynihan (born October 19, 1959) is an American lawyer, businessman and the chairman and CEO of Bank of America. He joined the board of directors,
following his promotion to president and CEO in 2010.
</item 10>

<item 11>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 11>

<item 12>
United Nations Security Council Resolution 862
United Nations Security Council resolution 862, adopted unanimously on 31 August 1993, after recalling resolutions 841 (1993), 861 (1993) and an agreement
between the President of Haiti and the Commander-in-Chief of the Armed Forces of Haiti, the Council reaffirmed the international community's commitment to a
solution in Haiti and discussed the establishment of a new police force in Haiti under a proposed United Nations Mission in Haiti (UNMIH).
</item 12>

<item 13>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 13>

<item 14>
Tanzania
IndyMac reported that during April 2008, Moody's and Standard & Poor's downgraded the ratings on a significant number of Mortgage-backed security (MBS) bonds
including $160 million of those issued by IndyMac and which the bank retained in its MBS portfolio. IndyMac concluded that these downgrades would have
negatively impacted the Company's risk-based capital ratio as of June 30, 2008. Had these lowered ratings been in effect at March 31, 2008, IndyMac concluded
that the bank's capital ratio would have been 9.27% total risk-based. IndyMac warned that if its regulators found its capital position to have fallen below
"well capitalized" (minimum 10% risk-based capital ratio) to "adequately capitalized" (8–10% risk-based capital ratio) the bank might no longer be able to use
brokered deposits as a source of funds.
</item 14>

<item 15>
Debt-to-GDP ratio
In 2016, United States public debt - to - GDP ratio was at 104.8%. The level of public debt in Japan 2013 was 243.2% of GDP, in China 22.4% and in India 66.7%,
according to the IMF, while the public debt - to - GDP ratio at the end of the 2nd quarter of 2016 was at 70.1% of GDP in Germany, 89.1% in the United Kingdom,
98.2% in France and 135.5% in Italy, according to Eurostat.
</item 15>

<item 16>
Cyprus Popular Bank
She tendered her resignation due to disagreements, with the Governor of the Central Bank of Cyprus and the Central Bank Board members, who amended the lawyers
of the legacy entity, without consulting her. Veteran banker Chris Pavlou who is an expert in Treasury and risk management took over as Special Administrator of
the legacy entity in April 2015 until December 2016. The legacy entity is pursuing legal action against former major shareholder Marfin Investment Group.
</item 16>

<item 17>
Banknotes of the pound sterling
In 2012 Northern Bank adopted the name of its Copenhagen - based parent company Danske Bank Group and rebranded its retail banking operation. In June 2013 the
bank issued a new series of £10 and £20 notes bearing the new brand name; at the same time it also announced that it would cease production of £50 and £100
notes. Older notes bearing the Northern Bank name will continue in circulation for some time as they are gradually withdrawn, and remain acceptable forms of
payment. In spite of the Danish name on the new notes, banknotes issued by Danske Bank are sterling notes and should not be confused with banknotes of the
Danish krone issued by the Danmarks Nationalbank, Denmark's central bank.
</item 17>

<item 18>
DeSoto Bridge
After the collapse of the I-35W Mississippi River bridge in Minneapolis on August 1, 2007, Minnesota Governor Tim Pawlenty ordered the DeSoto Bridge and two
other bridges in Minnesota to be inspected. The three bridges have a design similar to that of the former I-35W bridge.
</item 18>

<item 19>
Financial position of the United States
The financial position of the United States includes assets of at least $269.6 trillion (1576% of GDP) and debts of $145.8 trillion (852% of GDP) to produce a
net worth of at least $123.8 trillion (723% of GDP) as of Q1 2014.
</item 19>

<item 20>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 20>

<item 21>
European Central Bank
From late 2009 a handful of mainly southern eurozone member states started being unable to repay their national Euro-denominated government debt or to finance
the bail-out of troubled financial sectors under their national supervision without the assistance of third parties. This so-called European debt crisis began
after Greece's new elected government stopped masking its true indebtedness and budget deficit and openly communicated the imminent danger of a Greek sovereign
default. Seeing a sovereign default in the eurozone as a shock, the general public, international and European institutions, and the financial community started
to intensively reassess the economic situation and creditworthiness of eurozone states. Those eurozone states being assessed as not financially sustainable
enough on their current path, faced waves of credit rating downgrades and rising borrowing costs including increasing interest rate spreads. As a consequence,
the ability of these states to borrow new money to further finance their budget deficits or to refinance existing unsustainable debt levels was strongly
reduced.
</item 21>

<item 22>
Capital Bars
Capital Bars plc (formerly known as Break for the Border Group plc) is an Irish leisure company based in Dublin. Its core business is the acquisition,
development and operation of bars, hotels and restaurants, all based in Dublin city centre. Brothers Desmond and Liam O'Dwyer control the company as Joint
Managing Directors. After acquiring Capital Bars in 2001, the O’Dwyers took the company private the following year.
</item 22>

<item 23>
Money Monster
Flamboyant television financial expert Lee Gates is in the midst of the latest edition of his show, Money Monster. Less than 24 hours earlier, IBIS Clear
Capital's stock inexplicably cratered, apparently due to a glitch in a trading algorithm, costing investors $800 million. Lee planned to have IBIS CEO Walt
Camby appear for an interview about the crash, but Camby unexpectedly left for a business trip to Geneva.
</item 23>

<item 24>
Marshall Plan
The Marshall Plan (officially the European Recovery Program, ERP) was an American initiative to aid Western Europe, in which the United States gave over $12
billion (nearly $100 billion in 2016 US dollars) in economic assistance to help rebuild Western European economies after the end of World War II. The plan was
in operation for four years beginning on April 3, 1948. The goals of the United States were to rebuild war - torn regions, remove trade barriers, modernize
industry, improve European prosperity, and prevent the spread of Communism. The Marshall Plan required a lessening of interstate barriers, a dropping of many
regulations, and encouraged an increase in productivity, trade union membership, as well as the adoption of modern business procedures.
</item 24>

<item 25>
Bank of America Home Loans
Bank of America Home Loans is the mortgage unit of Bank of America. In 2008, Bank of America purchased the failing Countrywide Financial for $4.1 billion. In
2006, Countrywide financed 20% of all mortgages in the United States, at a value of about 3.5% of United States GDP, a proportion greater than any other single
mortgage lender.
</item 25>

<item 26>
Second Bank of the United States
The Second Bank of the United States, located in Philadelphia, Pennsylvania, was the second federally authorized Hamiltonian national bank in the United States
during its 20-year charter from February 1816 to January 1836. The bank's formal name, according to section 9 of its charter as passed by Congress, was "The
President, Directors, and Company, of the Bank of the United States."
</item 26>

<item 27>
RBC Bank
On June 19, 2011, PNC Financial Services agreed to buy RBC Bank USA from Royal Bank of Canada for $3.45 billion. The sale of RBC Bank closed in March 2012. Upon
acquisition, all RBC Bank branches were rebranded as PNC branches and the RBC Bank brand became dormant for US customers.
</item 27>

<item 28>
RBC Bank
RBC Bank is the trading name of RBC Bank (Georgia), N.A., the United States-based retail banking division of the Royal Bank of Canada (RBC) which is targeted
toward Canadian snowbirds, expatriates, and frequent tourists.
</item 28>

<item 29>
European Central Bank
The European Central Bank had stepped up the buying of member nations debt. In response to the crisis of 2010, some proposals have surfaced for a collective
European bond issue that would allow the central bank to purchase a European version of US Treasury bills. To make European sovereign debt assets more similar
to a US Treasury, a collective guarantee of the member states' solvency would be necessary.[b] But the German government has resisted this proposal, and other
analyses indicate that "the sickness of the euro" is due to the linkage between sovereign debt and failing national banking systems. If the European central
bank were to deal directly with failing banking systems sovereign debt would not look as leveraged relative to national income in the financially weaker member
states.
</item 29>

<item 30>
Too Big to Fail (book)
Too Big to Fail: The Inside Story of How Wall Street and Washington Fought to Save the Financial System—and Themselves, also known as Too Big to Fail: Inside
the Battle to Save Wall Street, is a non-fiction book by Andrew Ross Sorkin chronicling the events of the 2008 financial crisis and the collapse of Lehman
Brothers from the point of view of Wall Street CEOs and US government regulators. The book was released on October 20, 2009 by Viking Press.
</item 30>

<item 31>
North British and Mercantile Insurance
The North British and Mercantile Insurance Company was a British-based company founded in 1809 in Edinburgh and absorbed as a subsidiary of the Commercial Union
in 1959. The company was also known as the North British Insurance Company, North British Fire Office and North British Fire Insurance Company.
</item 31>

<item 32>
Graubündner Kantonalbank
The Graubundner Kantonalbank (known as Banca Cantonal Grigione in Italian) is a Swiss cantonal bank which is part of the 24 cantonal banks serving Switzerland's
26 cantons. The headquarters are located in Chur, and there are 67 branches around Graubünden.
</item 32>

<item 33>
Eswatini
The considerable spending did not lead to more growth and did not benefit the poor. Much of the increased spending has gone to current expenditures related to
wages, transfers, and subsidies. The wage bill today constitutes over 15% of GDP and 55% of total public spending; these are some of the highest levels on the
African continent. The recent rapid growth in SACU revenues has, however, reversed the fiscal situation, and a sizeable surplus was recorded since 2006. SACU
revenues today account for over 60% of total government revenues. On the positive side, the external debt burden has declined markedly over the last 20 years,
and domestic debt is almost negligible; external debt as a percent of GDP was less than 20% in 2006.
</item 33>

<item 34>
European Central Bank
The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The
basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations,
to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments
system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its
Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB
beforehand.
</item 34>

<item 35>
Tanzania
United States President Barack Obama and key advisers introduced a series of regulatory proposals in June 2009. The proposals address consumer protection,
executive pay, bank financial cushions or capital requirements, expanded regulation of the shadow banking system and derivatives, and enhanced authority for the
Federal Reserve to safely wind-down systemically important institutions, among others. In January 2010, Obama proposed additional regulations limiting the
ability of banks to engage in proprietary trading. The proposals were dubbed "The Volcker Rule", in recognition of Paul Volcker, who has publicly argued for the
proposed changes.
</item 35>

<item 36>
Standard Insurance Company
Standard Insurance Company, also branded as The Standard, is an American insurance and financial company which is a subsidiary of StanCorp Financial Group,
headquartered in Portland, Oregon. On July 23, 2015, Meiji Yasuda, a Japanese mutual insurance group, made an offer to purchase Stancorp Financial for $5
billion. The transaction was completed in the first quarter of 2016.
</item 36>

<item 37>
Bank of England
In 1998, it became an independent public organisation, wholly owned by the Treasury Solicitor on behalf of the government, with independence in setting monetary
policy.
</item 37>

<item 38>
Block Drug
Block Drug Company was a pharmaceutical company based in Jersey City, New Jersey, United States, that specialized in dental care products. Its most popular
products included Polident denture cleanser, Poli-Grip denture adhesive, Dentu-Creme denture toothpaste, Nytol sleeping pill, Tegrin medicated shampoo for
psoriasis, Lava hand soaps (acquired from Procter & Gamble), Beano and Phazyme anti-gas products, Balmex diaper rash ointments, and Sensodyne desensitizing
toothpaste.
</item 38>

<item 39>
Tanzania
In a June 2008 speech, President and CEO of the New York Federal Reserve Bank Timothy Geithner—who in 2009 became Secretary of the United States Treasury—placed
significant blame for the freezing of credit markets on a "run" on the entities in the "parallel" banking system, also called the shadow banking system. These
entities became critical to the credit markets underpinning the financial system, but were not subject to the same regulatory controls. Further, these entities
were vulnerable because of maturity mismatch, meaning that they borrowed short-term in liquid markets to purchase long-term, illiquid and risky assets. This
meant that disruptions in credit markets would make them subject to rapid deleveraging, selling their long-term assets at depressed prices. He described the
significance of these entities:
</item 39>

<item 40>
Philabundance
Philabundance is a non-profit food bank that serves the Philadelphia and Delaware Valley region of Pennsylvania, United States. It is the largest such
organization in the region.
</item 40>

<item 41>
Political corruption
Snyder and Strömberg found "that a poor fit between newspaper markets and political districts reduces press coverage of politics. ... Congressmen who are less
covered by the local press work less for their constituencies: they are less likely to stand witness before congressional hearings ... . Federal spending is
lower in areas where there is less press coverage of the local members of congress." Schulhofer-Wohl and Garrido found that the year after the Cincinnati Post
closed in 2007, "fewer candidates ran for municipal office in the Kentucky suburbs most reliant on the Post, incumbents became more likely to win reelection,
and voter turnout and campaign spending fell.
</item 41>

<item 42>
History of United States debt ceiling
The history of United States debt ceiling deals with movements in the United States debt ceiling since it was created in 1917. Management of the United States
public debt is an important part of the macroeconomics of the United States economy and finance system, and the debt ceiling is a limitation on the federal
government's ability to manage the economy and finance system. The debt ceiling is also a limitation on the federal government's ability to finance government
operations, and the failure of Congress to authorise an increase in the debt ceiling has resulted in crises, especially in recent years. The debt ceiling has
been suspended since October 30, 2015.
</item 42>

<item 43>
Cyprus Popular Bank
Cyprus Popular Bank (from 2006 to 2011 known as Marfin Popular Bank) was the second largest banking group in Cyprus behind the Bank of Cyprus until it was
'shuttered' in March 2013 and split into two parts. The 'good' Cypriot part was merged into the Bank of Cyprus (including insured deposits under 100,000 Euro)
and the 'bad' part or legacy entity holds all the overseas operations as well as uninsured deposits above 100,000 Euro, old shares and bonds. The uninsured
depositors were subject to a bail-in and became the new shareholders of the legacy entity. As at May 2017, the legacy entity is one of the largest shareholders
of Bank of Cyprus with 4.8% but does not hold a board seat. All the overseas operations, of the now defunct Cyprus Popular Bank, are also held by the legacy
entity, until they are sold by the Special Administrator, at first Ms Andri Antoniadou, who ran the legacy entity for two years, from March 2013 until 3 March
2015.
</item 43>

<item 44>
Tanzania
Countrywide, sued by California Attorney General Jerry Brown for "unfair business practices" and "false advertising" was making high cost mortgages "to
homeowners with weak credit, adjustable rate mortgages (ARMs) that allowed homeowners to make interest-only payments". When housing prices decreased, homeowners
in ARMs then had little incentive to pay their monthly payments, since their home equity had disappeared. This caused Countrywide's financial condition to
deteriorate, ultimately resulting in a decision by the Office of Thrift Supervision to seize the lender.
</item 44>

<item 45>
Late Middle Ages
In the late 13th and early 14th centuries, a process took place – primarily in Italy but partly also in the Empire – that historians have termed a 'commercial
revolution'. Among the innovations of the period were new forms of partnership and the issuing of insurance, both of which contributed to reducing the risk of
commercial ventures; the bill of exchange and other forms of credit that circumvented the canonical laws for gentiles against usury, and eliminated the dangers
of carrying bullion; and new forms of accounting, in particular double-entry bookkeeping, which allowed for better oversight and accuracy.
</item 45>

<item 46>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 46>

<item 47>
European Central Bank
However, if the debt rescheduling causes losses on loans held by European banks, it weakens the private banking system, which then puts pressure on the central
bank to come to the aid of those banks. Private-sector bond holders are an integral part of the public and private banking system. Another possible response is
for wealthy member countries to guarantee or purchase the debt of countries that have defaulted or are likely to default. This alternative requires that the tax
revenues and credit of the wealthy member countries be used to refinance the previous borrowing of the weaker member countries, and is politically
controversial.
</item 47>

<item 48>
National debt of the United States
As of September 2014, foreigners owned $6.06 trillion of U.S. debt, or approximately 47% of the debt held by the public of $12.8 trillion and 34% of the total
debt of $17.8 trillion. As of 2018, the largest holders were China, Japan, Ireland, and Brazil.
</item 48>

<item 49>
Subsidiary alliance
It was framed by Lord Wellesley, British Governor - General in India from 1798 to 1805. Early in his governorship, Wellesley adopted a policy of
non-intervention in the princely states, but he later adopted the policy of forming subsidiary alliances, which played a major role in the expansion of British
rule in India.
</item 49>

<item 50>
Statutory liquidity ratio
The SLR is commonly used to control inflation and fuel growth, by increasing or decreasing it respectively. This counter acts by decreasing or increasing the
money supply in the system respectively. Indian banks' holdings of government securities are now close to the statutory minimum that banks are required to hold
to comply with existing regulation. When measured in rupees, such holdings decreased for the first time in a little less than 40 years (since the
nationalisation of banks in 1969) in 2005 -- 06. currently it is 20 percent.
</item 50>
=== END ITEM id=7672e8538018a6c5 ===

=== ITEM id=64640f0b50306588 ===
Gold sentences and facts:
Sentence 0: After a triumphal success and exhaustive touring throughout the USSR, Autograph became the first Soviet rock-group to achieve commercial success in the West, having toured more than 30 countries. On July 13, 1985, the band - the only one to represent the entire Eastern Europe - took part in Bob Geldof's Live Aid concert, performing before more than 2.5 billion people worldwide (transmitted live from Moscow). The signature song they performed was "Нам нужен мир" (or "Nam Nuzhen Mir - We Need Peace").
  Fact 0.0: After a triumphal success and exhaustive touring throughout the USSR, Autograph became the first Soviet rock-group to achieve commercial success in the West.
  Fact 0.1: Autograph has toured more than 30 countries.
  Fact 0.2: On July 13, 1985, Autograph took part in Bob Geldof's Live Aid concert.
  Fact 0.3: Autograph was the only band to represent the entire Eastern Europe at Live Aid.
  Fact 0.4: Live Aid performed before more than 2.5 billion people worldwide.
  Fact 0.5: The Live Aid performance was transmitted live from Moscow.
  Fact 0.6: The signature song Autograph performed was 'Нам нужен мир' (also 'Nam Nuzhen Mir - We Need Peace').
Sentence 1: On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise of the UN".
  Fact 1.0: On 27 June 1950, two days after the KPA invaded, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait.
  Fact 1.1: Truman dispatched the Seventh Fleet to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC).
  Fact 1.2: The Chinese entered the war three months after 27 June 1950.
  Fact 1.3: On 4 August 1950, the PRC invasion of Taiwan was aborted.
  Fact 1.4: On 4 August 1950, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's Taiwan invasion force was reorganized into the PLA North East Frontier Force.
  Fact 1.5: China justified its entry into the war as a response to 'American aggression in the guise of the UN'.
Sentence 2: Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires. Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
  Fact 2.0: Trotsky and others believed that the revolution could only succeed in Russia as part of a world revolution.
  Fact 2.1: Lenin wrote extensively on the matter.
  Fact 2.2: Lenin famously declared that Imperialism was the highest stage of capitalism.
  Fact 2.3: After Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union.
  Fact 2.4: Stalin's policy created the model for subsequent inward-looking Stalinist states.
  Fact 2.5: Stalin's policy purged the early Internationalist elements.
  Fact 2.6: The internationalist tendencies of the early revolution were abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War.
  Fact 2.7: In the late 1950s, in the after-Stalin period called the 'thaw', Nikita Khrushchev became the new political leader.
  Fact 2.8: Khrushchev put even more pressure on Soviet-American relations, starting a new wave of anti-imperialist propaganda.
  Fact 2.9: In his speech on the UN conference in 1960, Khrushchev announced the continuation of the war on imperialism.
  Fact 2.10: Khrushchev stated that soon the people of different countries will come together and overthrow their imperialist leaders.
  Fact 2.11: The Soviet Union declared itself anti-imperialist.
  Fact 2.12: Critics argue that the Soviet Union exhibited tendencies common to historic empires.
  Fact 2.13: Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states.
  Fact 2.14: It has been argued that the USSR practiced colonialism as did other imperial powers.
  Fact 2.15: It has been argued that the USSR was carrying on the old Russian tradition of expansion and control.
  Fact 2.16: Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade.
  Fact 2.17: The ideas of imperialism were widely spread in action on the higher levels of government.
  Fact 2.18: Non-Russian Marxists within the Russian Federation and later the USSR, such as Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of Russian imperialism and colonialism.

Retrieved items:
<item 1>
Korean War
The Chinese intervention in late October 1950 bolstered the Korean People's Air Force (KPAF) of North Korea with the MiG-15, one of the world's most advanced
jet fighters. The fast, heavily armed MiG outflew first-generation UN jets such as the F-80 (United States Air Force) and Gloster Meteors (Royal Australian Air
Force), posing a real threat to B-29 Superfortress bombers even under fighter escort. Fearful of confronting the United States directly, the Soviet Union denied
involvement of their personnel in anything other than an advisory role, but air combat quickly resulted in Soviet pilots dropping their code signals and
speaking over the wireless in Russian. This known direct Soviet participation was a casus belli that the UN Command deliberately overlooked, lest the war for
the Korean peninsula expand to include the Soviet Union, and potentially escalate into atomic warfare.
</item 1>

<item 2>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 2>

<item 3>
Korean War
In April 1950, Stalin gave Kim permission to invade the South under the condition that Mao would agree to send reinforcements if they became needed. Stalin made
it clear that Soviet forces would not openly engage in combat, to avoid a direct war with the Americans. Kim met with Mao in May 1950. Mao was concerned that
the Americans would intervene but agreed to support the North Korean invasion. China desperately needed the economic and military aid promised by the Soviets.
At that time, the Chinese were in the process of demobilizing half of the PLA's 5.6 million soldiers. However, Mao sent more ethnic Korean PLA veterans to Korea
and promised to move an army closer to the Korean border. Once Mao's commitment was secured, preparations for war accelerated.
</item 3>

<item 4>
Imperialism
One key figure in the plans for what would come to be known as American Empire, was a geographer named Isiah Bowman. Bowman was the director of the American
Geographical Society in 1914. Three years later in 1917, he was appointed to then President Woodrow Wilson's inquiry in 1917. The inquiry was the idea of
President Wilson and the American delegation from the Paris Peace Conference. The point of this inquiry was to build a premise that would allow for U.S
authorship of a 'new world' which was to be characterized by geographical order. As a result of his role in the inquiry, Isiah Bowman would come to be known as
Wilson's geographer.
</item 4>

<item 5>
History of Korea
After the end of WWII in 1945, the Allies divided the country into a northern area, protected by the Soviets, and a southern area protected primarily by the
United States. In 1948, when the powers failed to agree on the formation of a single government, this partition became the modern states of North and South
Korea. The peninsula was divided at the 38th Parallel: the ``Republic of Korea ''was created in the south, with the backing of the US and Western Europe, and
the`` Democratic People's Republic of Korea'' in the north, with the backing of the Soviets and the communist People's Republic of China. The new premier of
North Korea, Kim il - Sung launched the Korean War in 1950 in an attempt to reunify the country under Communist rule. After immense material and human
destruction, the conflict ended with a cease - fire in 1953. The two nations officially remain at war because a peace treaty was never signed. Both states were
accepted into the United Nations in 1991.
</item 5>

<item 6>
Korean War
On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet
to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with
the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan
invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise
of the UN".
</item 6>

<item 7>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 7>

<item 8>
Korean War
On 25 June 1950, the United Nations Security Council unanimously condemned the North Korean invasion of the Republic of Korea, with UN Security Council
Resolution 82. The Soviet Union, a veto-wielding power, had boycotted the Council meetings since January 1950, protesting that the Republic of China (Taiwan),
not the People's Republic of China, held a permanent seat in the UN Security Council. After debating the matter, the Security Council, on 27 June 1950,
published Resolution 83 recommending member states provide military assistance to the Republic of Korea. On 27 June President Truman ordered U.S. air and sea
forces to help the South Korean regime. On 4 July the Soviet Deputy Foreign Minister accused the United States of starting armed intervention on behalf of South
Korea.
</item 8>

<item 9>
Korean War
Korea was ruled by Imperial Japan from 1910 until the closing days of World War II. In August 1945, the Soviet Union declared war on Imperial Japan, as a result
of an agreement with the United States, and liberated Korea north of the 38th parallel. U.S. forces subsequently moved into the south. By 1948, as a product of
the Cold War between the Soviet Union and the United States, Korea was split into two regions, with separate governments. Both claimed to be the legitimate
government of all of Korea, and neither accepted the border as permanent. The conflict escalated into open warfare when North Korean forces -- supported by the
Soviet Union and China -- moved into the south on 25 June 1950. On 27 June, the United Nations Security Council authorized the formation and dispatch of UN
forces to Korea to repel what was recognized as a North Korean invasion. Twenty - one countries of the United Nations eventually contributed to the UN force,
with the United States providing 88% of the UN's military personnel.
</item 9>

<item 10>
Korean War
A major consideration was the possible Soviet reaction in the event that the US intervened. The Truman administration was fretful that a war in Korea was a
diversionary assault that would escalate to a general war in Europe once the United States committed in Korea. At the same time, "[t]here was no suggestion from
anyone that the United Nations or the United States could back away from [the conflict]". Yugoslavia–a possible Soviet target because of the Tito-Stalin
Split—was vital to the defense of Italy and Greece, and the country was first on the list of the National Security Council's post-North Korea invasion list of
"chief danger spots". Truman believed if aggression went unchecked a chain reaction would be initiated that would marginalize the United Nations and encourage
Communist aggression elsewhere. The UN Security Council approved the use of force to help the South Koreans and the US immediately began using what air and
naval forces that were in the area to that end. The Administration still refrained from committing on the ground because some advisers believed the North
Koreans could be stopped by air and naval power alone.
</item 10>
=== END ITEM id=64640f0b50306588 ===

=== ITEM id=6e3ae65645b39207 ===
Gold sentences and facts:
Sentence 0: Fastrada became the third wife of Charlemagne, marrying him in October 783 at Worms, Germany, a few months after Queen Hildegard’s death. A probable reason behind the marriage was to solidify a Frankish alliance east of the Rhine when Charles was still fighting the Saxons.
  Fact 0.0: Fastrada became the third wife of Charlemagne.
  Fact 0.1: Fastrada married Charlemagne in October 783 at Worms, Germany.
  Fact 0.2: Fastrada married Charlemagne a few months after Queen Hildegard's death.
  Fact 0.3: A probable reason behind the marriage was to solidify a Frankish alliance east of the Rhine.
  Fact 0.4: The marriage occurred when Charles was still fighting the Saxons.
Sentence 1: The Carnival of Malmedy is locally called Cwarmê. Even if Malmedy is located in the east Belgium, near the German-speaking area, the Cwarmê is a pure walloon and Latin carnival. The celebration takes place during 4 days before the Shrove Tuesday. The Cwarmê Sunday is the most important and insteresting to see. All the old traditional costumes parade in the street. The Cwarmê is a "street carnival" and is not only a parade. People who are disguised pass through the crowd and perform a part of the traditional costume they wear. The famous traditional costumes at the Cwarmê of Malmedy are the Haguète, the Longuès-Brèsses and the Long-Né.
  Fact 1.0: The Carnival of Malmedy is locally called Cwarmê.
  Fact 1.1: Malmedy is located in east Belgium, near the German-speaking area.
  Fact 1.2: The Cwarmê is a pure Walloon and Latin carnival.
  Fact 1.3: The celebration takes place during 4 days before Shrove Tuesday.
  Fact 1.4: The Cwarmê Sunday is the most important and interesting to see.
  Fact 1.5: All the old traditional costumes parade in the street during the Cwarmê.
  Fact 1.6: The Cwarmê is a "street carnival".
  Fact 1.7: The Cwarmê is not only a parade.
  Fact 1.8: People who are disguised pass through the crowd at the Cwarmê.
  Fact 1.9: Disguised people at the Cwarmê perform a part of the traditional costume they wear.
  Fact 1.10: The famous traditional costumes at the Cwarmê of Malmedy are the Haguète, the Longuès-Brèsses and the Long-Né.
Sentence 2: Guido Maus (born 5 November 1964, Malmedy) is a Belgian-born gallery owner, gallerist, curator, and long-time collector of contemporary art currently living and working in Birmingham, Alabama.
  Fact 2.0: Guido Maus was born on 5 November 1964 in Malmedy.
  Fact 2.1: Guido Maus is a Belgian-born gallery owner, gallerist, curator, and long-time collector of contemporary art.
  Fact 2.2: Guido Maus is currently living and working in Birmingham, Alabama.
Sentence 3: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 3.0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance".
  Fact 3.1: Literacy increased during the Carolingian Renaissance.
  Fact 3.2: Development in the arts, architecture and jurisprudence increased during the Carolingian Renaissance.
  Fact 3.3: Development in liturgical and scriptural studies increased during the Carolingian Renaissance.
  Fact 3.4: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 3.5: Alcuin brought the education available in the monasteries of Northumbria.
  Fact 3.6: Charlemagne's chancery, or writing office, made use of a new script today known as Carolingian minuscule.
  Fact 3.7: The Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 3.8: Charlemagne sponsored changes in church liturgy.
  Fact 3.9: Charlemagne imposed the Roman form of church service on his domains.
  Fact 3.10: Charlemagne sponsored the use of Gregorian chant in liturgical music for the churches.
  Fact 3.11: An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics.
  Fact 3.12: The aim of copying and disseminating basic works was encouraging learning.
  Fact 3.13: New works on religious topics and schoolbooks were also produced.
  Fact 3.14: Grammarians of the period modified the Latin language.
  Fact 3.15: Grammarians changed Latin from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government.
  Fact 3.16: By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.

Retrieved items:
<item 1>
Czech language
Around the sixth century AD, a tribe of Slavs arrived in a portion of Central Europe. According to legend they were led by a hero named Čech, from whom the word
"Czech" derives. The ninth century brought the state of Great Moravia, whose first ruler (Rastislav of Moravia) invited Byzantine ruler Michael III to send
missionaries in an attempt to reduce the influence of East Francia on religious and political life in his country. These missionaries, Constantine and
Methodius, helped to convert the Czechs from traditional Slavic paganism to Christianity and established a church system. They also brought the Glagolitic
alphabet to the West Slavs, whose language was previously unwritten. This language, later known as Proto-Czech, was beginning to separate from its fellow West
Slavic hatchlings Proto-Slovak, Proto-Polish and Proto-Sorbian. Among other features, Proto-Czech was marked by its ephemeral use of the voiced velar fricative
consonant (/ɣ/) and consistent stress on the first syllable.
</item 1>

<item 2>
Dutch language
In the United States, an almost extinct dialect of Dutch, Jersey Dutch, spoken by descendants of 17th-century Dutch settlers in Bergen and Passaic counties, was
still spoken as late as 1921. Other Dutch-based creole languages once spoken in the Americas include Mohawk Dutch (in Albany, New York), Berbice (in Guyana),
Skepi (in Essequibo, Guyana) and Negerhollands (in the United States Virgin Islands). Pennsylvania Dutch is not a member of the set of Dutch dialects and is
less misleadingly called Pennsylvania German.
</item 2>

<item 3>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 3>

<item 4>
Carnival
The Carnival of Malmedy is locally called Cwarmê. Even if Malmedy is located in the east Belgium, near the German-speaking area, the Cwarmê is a pure walloon
and Latin carnival. The celebration takes place during 4 days before the Shrove Tuesday. The Cwarmê Sunday is the most important and insteresting to see. All
the old traditional costumes parade in the street. The Cwarmê is a "street carnival" and is not only a parade. People who are disguised pass through the crowd
and perform a part of the traditional costume they wear. The famous traditional costumes at the Cwarmê of Malmedy are the Haguète, the Longuès-Brèsses and the
Long-Né.
</item 4>

<item 5>
Carnival
Some Belgian cities hold Carnivals during Lent. One of the best-known is Stavelot, where the Carnival de la Laetare takes place on Laetare Sunday, the fourth
Sunday of Lent. The participants include the Blancs-Moussis, who dress in white, carry long red noses and parade through town attacking bystanders with confetti
and dried pig bladders. The town of Halle also celebrates on Laetare Sunday. Belgium's oldest parade is the Carnival Parade of Maaseik, also held on Laetare
Sunday, which originated in 1865.
</item 5>

<item 6>
Guido Maus
Guido Maus (born 5 November 1964, Malmedy) is a Belgian-born gallery owner, gallerist, curator, and long-time collector of contemporary art currently living and
working in Birmingham, Alabama.
</item 6>

<item 7>
Fastrada
Fastrada became the third wife of Charlemagne, marrying him in October 783 at Worms, Germany, a few months after Queen Hildegard’s death. A probable reason
behind the marriage was to solidify a Frankish alliance east of the Rhine when Charles was still fighting the Saxons.
</item 7>

<item 8>
Dutch language
Until roughly the 16th century, speakers of all the varieties of the West Germanic languages from the mouth of the Rhine to the Alps had been accustomed to
refer to their native speech as Dietsch, (Neder)duyts or some other cognate of theudisk. This let inevitably to confusion since similar terms referred to
different languages. Therefore, in the 16th century, a differentiation took place. Owing to Dutch commercial and colonial rivalry in the 16th and 17th
centuries, the English term came to refer exclusively to the Dutch. A notable exception is Pennsylvania Dutch, which is a West Central German variety called
Deitsch by its speakers. Jersey Dutch, on the other hand, as spoken until the 1950s in New Jersey, is a Dutch-based creole.
</item 8>

<item 9>
Dialect
The Low German varieties spoken in Germany are often counted among the German dialects. This reflects the modern situation where they are roofed by standard
German. This is different from the situation in the Middle Ages when Low German had strong tendencies towards an ausbau language.
</item 9>

<item 10>
Carantania
In 828, Carantania finally became a margraviate of the Carolingian Empire. The local princes were deposed for following the anti-Frankish rebellion of the Lower
Pannonian prince Ljudevit Posavski and replaced by a Germanic (primarily Bavarian) ascendancy. By the 843 Treaty of Verdun, it passed into the hands of Louis
the German (804–876) who, according to the "Annales Fuldenses" (863), gave the title of a "prefect of the Carantanians" ("praelatus Carantanis") to his eldest
son Carloman. In 887 Arnulf of Carinthia (850–899), a grandson of Louis the German, assumed his title of King of the East Franks and became the first Duke of
Carinthia.
</item 10>
=== END ITEM id=6e3ae65645b39207 ===
