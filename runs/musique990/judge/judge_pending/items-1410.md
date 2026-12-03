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

=== ITEM id=2bbfc3415fe01107 ===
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
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 1>

<item 2>
European Central Bank
The Executive Board is responsible for the implementation of monetary policy (defined by the Governing Council) and the day-to-day running of the bank. It can
issue decisions to national central banks and may also exercise powers delegated to it by the Governing Council. It is composed of the President of the Bank
(currently Mario Draghi), the Vice-President (currently Vitor Constâncio) and four other members. They are all appointed for non-renewable terms of eight years.
They are appointed "from among persons of recognised standing and professional experience in monetary or banking matters by common accord of the governments of
the Member States at the level of Heads of State or Government, on a recommendation from the Council, after it has consulted the European Parliament and the
Governing Council of the ECB". The Executive Board normally meets every Tuesday.
</item 2>

<item 3>
European Union law
The European Commission is the main executive body of the European Union. Article 17(1) of the Treaty on European Union states the Commission should "promote
the general interest of the Union" while Article 17(3) adds that Commissioners should be "completely independent" and not "take instructions from any
Government". Under article 17(2), "Union legislative acts may only be adopted on the basis of a Commission proposal, except where the Treaties provide
otherwise." This means that the Commission has a monopoly on initiating the legislative procedure, although the Council is the "de facto catalyst of many
legislative initiatives". The Parliament can also formally request the Commission to submit a legislative proposal but the Commission can reject such a
suggestion, giving reasons. The Commission's President (currently an ex-Luxembourg Prime Minister, Jean-Claude Juncker) sets the agenda for the EU's work.
Decisions are taken by a simple majority vote, usually through a "written procedure" of circulating the proposals and adopting if there are no objections.
</item 3>

<item 4>
European Central Bank
The European Central Bank had stepped up the buying of member nations debt. In response to the crisis of 2010, some proposals have surfaced for a collective
European bond issue that would allow the central bank to purchase a European version of US Treasury bills. To make European sovereign debt assets more similar
to a US Treasury, a collective guarantee of the member states' solvency would be necessary.[b] But the German government has resisted this proposal, and other
analyses indicate that "the sickness of the euro" is due to the linkage between sovereign debt and failing national banking systems. If the European central
bank were to deal directly with failing banking systems sovereign debt would not look as leveraged relative to national income in the financially weaker member
states.
</item 4>

<item 5>
Primus inter pares
Various modern figures such as the Chair of the Federal Reserve, the prime minister of parliamentary regimes, the Federal President of Switzerland, the Chief
Justice of the United States, the Archbishop of Canterbury of the Anglican Communion and the Ecumenical Patriarch of the Eastern Orthodox Church fall under both
senses: bearing higher status and various additional powers while remaining still merely equal to their peers in important senses.
</item 5>

<item 6>
President of the European Parliament
President of the European Parliament Logo of the Parliament Flag of the EU Incumbent Antonio Tajani since 17 January 2017 European Parliament Institutions of
the European Union Style Mr. President (When addressed in the Parliament) Status Presiding officer Member of European Parliament Residence Louise Weiss building
Seat Strasbourg, France Appointer European Parliament Term length Two years and six months, renewable once Inaugural holder Paul Henri Spaak / Robert Schuman
Formation 1952 / 1958 Deputy Vice President of the European Parliament Website europarl.europa.eu
</item 6>

<item 7>
European Central Bank
From late 2009 a handful of mainly southern eurozone member states started being unable to repay their national Euro-denominated government debt or to finance
the bail-out of troubled financial sectors under their national supervision without the assistance of third parties. This so-called European debt crisis began
after Greece's new elected government stopped masking its true indebtedness and budget deficit and openly communicated the imminent danger of a Greek sovereign
default. Seeing a sovereign default in the eurozone as a shock, the general public, international and European institutions, and the financial community started
to intensively reassess the economic situation and creditworthiness of eurozone states. Those eurozone states being assessed as not financially sustainable
enough on their current path, faced waves of credit rating downgrades and rising borrowing costs including increasing interest rate spreads. As a consequence,
the ability of these states to borrow new money to further finance their budget deficits or to refinance existing unsustainable debt levels was strongly
reduced.
</item 7>

<item 8>
European Union law
Although the European Union does not have a codified constitution, like every political body it has laws which "constitute" its basic governance structure. The
EU's primary constitutional sources are the Treaty on European Union (TEU) and the Treaty on the Functioning of the European Union (TFEU), which have been
agreed or adhered to among the governments of all 28 member states. The Treaties establish the EU's institutions, list their powers and responsibilities, and
explain the areas in which the EU can legislate with Directives or Regulations. The European Commission has the initiative to propose legislation. During the
ordinary legislative procedure, the Council (which are ministers from member state governments) and the European Parliament (elected by citizens) can make
amendments and must give their consent for laws to pass. The Commission oversees departments and various agencies that execute or enforce EU law. The "European
Council" (rather than the Council, made up of different government Ministers) is composed of the Prime Ministers or executive Presidents of the member states.
It appoints the Commissioners and the board of the European Central Bank.
</item 8>

<item 9>
Greece
According to the Constitution, executive power is exercised by the President of the Republic and the Government. From the Constitutional amendment of 1986 the
President's duties were curtailed to a significant extent, and they are now largely ceremonial; most political power thus lies in the hands of the Prime
Minister. The position of Prime Minister, Greece's head of government, belongs to the current leader of the political party that can obtain a vote of confidence
by the Parliament. The President of the Republic formally appoints the Prime Minister and, on his recommendation, appoints and dismisses the other members of
the Cabinet.
</item 9>

<item 10>
European Central Bank
However, if the debt rescheduling causes losses on loans held by European banks, it weakens the private banking system, which then puts pressure on the central
bank to come to the aid of those banks. Private-sector bond holders are an integral part of the public and private banking system. Another possible response is
for wealthy member countries to guarantee or purchase the debt of countries that have defaulted or are likely to default. This alternative requires that the tax
revenues and credit of the wealthy member countries be used to refinance the previous borrowing of the weaker member countries, and is politically
controversial.
</item 10>

<item 11>
Governor of the Bank of England
The 120th and current Governor is the Canadian Mark Carney, appointed in 2013. He is the first non-Briton to be appointed to the post, but made a commitment to
the Prime Minister to take up British citizenship.
</item 11>

<item 12>
European Central Bank
The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and
administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the
world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital
stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in
Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former
managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction
of the new headquarters.
</item 12>

<item 13>
Corina Crețu
Corina Crețu (born June 24, 1967 in Bucharest) is a Romanian politician and the incumbent European Commissioner for Regional Policy. Crețu is a member of the
Romanian PRO Romania and former Member of the European Parliament (sitting with the Progressive Alliance of Socialists and Democrats). Between June 2014 and
October 2014, she served as a Vice-President of the European Parliament.
</item 13>

<item 14>
European Union law
It appoints the Commissioners and the board of the European Central Bank. The European Court of Justice is the supreme judicial body which interprets EU law,
and develops it through precedent. The Court can review the legality of the EU institutions' actions, in compliance with the Treaties. It can also decide upon
claims for breach of EU laws from member states and citizens.
</item 14>

<item 15>
Bank of England
In 1998, it became an independent public organisation, wholly owned by the Treasury Solicitor on behalf of the government, with independence in setting monetary
policy.
</item 15>

<item 16>
European Central Bank
Although the ECB is governed by European law directly and thus not by corporate law applying to private law companies, its set-up resembles that of a
corporation in the sense that the ECB has shareholders and stock capital. Its capital is five billion euros which is held by the national central banks of the
member states as shareholders. The initial capital allocation key was determined in 1998 on the basis of the states' population and GDP, but the key is
adjustable. Shares in the ECB are not transferable and cannot be used as collateral.
</item 16>

<item 17>
Vincenzo Lavarra
Vincenzo Lavarra (born January 27, 1954) is an Italian politician and a Member of the European Parliament. He is a member of the Democrats of the Left (DS),
which is a part of the Socialist Group in the European Parliament. Lavarra is a member of the Committee on Industry, Research and Energy and the delegation for
relations with the countries of Southeast Asia and the Association of Southeast Asian Nations. He is a substitute on the Committee on Agriculture and Rural
Development and the delegation for relations with the People's Republic of China.
</item 17>

<item 18>
Federal Reserve Board of Governors
The Board of Governors of the Federal Reserve System, commonly known as the Federal Reserve Board, is the main governing body of the Federal Reserve System. It
is charged with overseeing the Federal Reserve Banks and with helping implement monetary policy of the United States. Governors are appointed by the President
of the United States and confirmed by the Senate for staggered 14 - year terms.
</item 18>

<item 19>
Federal Reserve
The U.S. Congress established three key objectives for monetary policy in the Federal Reserve Act: maximizing employment, stabilizing prices, and moderating
long - term interest rates. The first two objectives are sometimes referred to as the Federal Reserve's dual mandate. Its duties have expanded over the years,
and currently also include supervising and regulating banks, maintaining the stability of the financial system, and providing financial services to depository
institutions, the U.S. government, and foreign official institutions. The Fed conducts research into the economy and provides numerous publications, such as the
Beige Book and the FRED database.
</item 19>

<item 20>
European Central Bank
The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The
basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations,
to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments
system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its
Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB
beforehand.
</item 20>
=== END ITEM id=2bbfc3415fe01107 ===
