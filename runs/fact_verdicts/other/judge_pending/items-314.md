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

=== ITEM id=9a7b8ca5bc70ed9a ===
Gold sentences and facts:
Sentence 0: The Pakistani National Assembly ( Urdu : قومی اسمبلئ پاکستان ‬ ‎ -- Qaumī Asimbli'e Pākistān ) ; is the lower house of the bicameral Majlis - e-Shura , which also comprises the President of Pakistan and Senate ( upper house ) . The National Assembly and the Senate both convene at Parliament House in Islamabad . The National Assembly is a democratically elected body consisting of a total of 332 members who are referred to as Members of the National Assembly ( MNAs ) , of which 272 are directly elected members and 70 reserved seats for women and religious minorities . A political party must secure 172 seats to obtain and preserve a majority .
  Fact 0.0: The Pakistani National Assembly is the lower house of the bicameral Majlis-e-Shura.
  Fact 0.1: The Urdu name of the Pakistani National Assembly is Qaumī Asimbli'e Pākistān.
  Fact 0.2: The Majlis-e-Shura also comprises the President of Pakistan.
  Fact 0.3: The Majlis-e-Shura also comprises the Senate, which is the upper house.
  Fact 0.4: The National Assembly convenes at Parliament House in Islamabad.
  Fact 0.5: The Senate convenes at Parliament House in Islamabad.
  Fact 0.6: The National Assembly is a democratically elected body.
  Fact 0.7: The National Assembly has a total of 332 members.
  Fact 0.8: The members of the National Assembly are referred to as Members of the National Assembly (MNAs).
  Fact 0.9: 272 members of the National Assembly are directly elected.
  Fact 0.10: 70 members of the National Assembly hold reserved seats for women and religious minorities.
  Fact 0.11: A political party must secure 172 seats to obtain a majority.
  Fact 0.12: A political party must secure 172 seats to preserve a majority.

Retrieved items:
<item 1>
National Assembly of Pakistan
96 % 27 8 0 0 8 Total 45,388,404 100 % 266 266 60 10 336 Withheld : NA - 103 , NA - 237 ; Postponed : NA - 38 ; Re-poll ordered : NA - 46 ; Terminated : NA - 83
, NA - 254 Source : Detailed Results General Elections - 2013 , Reserve Seats Women , Reserve Seats Minorities Dissolution ( edit ) National Assembly can be
dissolved at the initiative of the Prime Minister . If dissolved , new elections are conducted for the Assembly . Article 58 of the Constitution of Pakistan
deals with the dissolution of the Assembly : 58 . Dissolution of the National Assembly : ( 1 ) The President shall dissolve the National Assembly if so advised
by the Prime Minister ; and the National Assembly shall , unless sooner dissolved , stand dissolved at the expiration of forty - eight hours after the Prime
Minister has so advised .
</item 1>

<item 2>
Pakistan’s National Assembly is the elected lower house, with 332 seats: 272 directly elected by universal adult suffrage and 70 reserved for women and
religious minorities, allocated proportionally among parties. A majority requires 172 seats. Members serve five-year terms; the prime minister, not the
president, dissolves the Assembly. The 13th Assembly, elected in 2008, dissolved on 17 March 2013. The Senate has 104 members, equally representing provinces,
serving stagger
</item 2>

<item 3>
National Assembly of Pakistan
National Assembly of Pakistan - wikipedia National Assembly of Pakistan Jump to : navigation , search For List of MNAs elected in Pakistani general election ,
2013 , see List of MNAs elected in Pakistani general election , 2013 . National Assembly of Pakistan قومی اسمبلئ پاکستان ‬ 14th National Assembly of Pakistan
Type Type Lower house of the Parliament of Pakistan Leadership Speaker Ayaz Sadiq ( PML - N ) Since 9 November 2015 Deputy Speaker Javed Abbasi ( PML - N )
Since 3 June 2013 Leader of House Shahid Khaqan Abbasi ( PML - N ) Since 1 August 2017 Leader of Opposition Khurshid Shah ( PPP ) Since 7 June 2013 Structure
Seats 332 ( 3 vacant ) Political groups Government Coalition ( 209 ) PML -- N ( 188 ) JUI -- F ( 13 ) PML -- F ( 5 ) NPP ( 2 ) NP ( 1 ) Opposition ( 130 ) PPP (
47 ) PTI ( 32 ) MQM ( 24 ) JI ( 4 ) PkMAP (
</item 3>

<item 4>
National Assembly of Pakistan
- 26 ( Bannu ) NA - 27 ( Lakki Marwat ) NA - 28 ( Buner ) NA - 29 ( Swat - I ) NA - 30 ( Swat - II ) NA - 31 ( Shangla ) NA - 32 ( Chitral ) NA - 33 ( Upper Dir
- cum - Lower Dir ) NA - 34 ( Lower Dir ) NA - 35 ( Malakand ) National Assembly constituencies from Islamabad and FATA ( NA - 36 to NA - 49 ) NA - 36 ( Tribal
Area - I ) NA - 37 ( Tribal Area - II ) NA - 38 ( Tribal Area - III ) NA - 39 ( Tribal Area - IV ) NA - 40 ( Tribal Area - V ) NA - 41 ( Tribal Area - VI ) NA -
42 ( Tribal Area - VII ) NA - 43 ( Tribal Area - VIII ) NA - 44 ( Tribal Area - IX ) NA - 45 ( Tribal Area - X ) NA - 46 ( Tribal Area - XI ) NA - 47 ( Tribal
Area - XII ) NA - 48 ( Islamabad - I ) NA - 49 ( Islamabad -
</item 4>

<item 5>
National Assembly of Pakistan
Seat distribution ( edit ) In the 14th Assembly , the seats have been allocated among the four provinces , federally - administered area , and capital territory
of Pakistan as follows : Province General Women Total Punjab 148 35 183 Sindh 61 14 75 KPK 35 8 43 Balochistan 14 17 FATA 12 - 12 Federal Capital - See also (
edit ) Speaker of National Assembly Senate of Pakistan Politics of Pakistan Prime Minister of Pakistan Constitution of Pakistan President of Pakistan Supreme
Court of Pakistan Pakistan Bar Council Punjab Bar Council Supreme Court Bar Association of Pakistan List of Pakistan National Assembly Seats List of provincial
governments of Pakistan showing provincial assemblies Notes ( edit ) ^ Jump up to : `` PML - N 's Ayaz Sadiq elected Speaker , Murtaza Abbasi Deputy Speaker in
NA '' . Dawn News . 3 June 2013 . Retrieved 6 June 2013 . Jump up ^ `` PPP 's Khursheed Shah declared leader of opposition in NA '' . Dawn News . 7 June 2013 .
Retrieved 7 June 2013 .
</item 5>

<item 6>
National Assembly of Pakistan
The committees have also been empowered to invite or summon before it any member or any other person having a special interest in relation to any matter under
its consideration and may hear expert evidence and hold public hearing . Composition and elections ( edit ) The composition of the National Assembly is
specified in Article 51 of the Constitution of Pakistan . There are a total of 332 seats in the National Assembly . Of these , 272 are filled by direct
elections . In addition , the Pakistani Constitution reserves 10 seats for religious minorities and 60 seats for women , to be filled by proportional
representation among parties with more than 5 % of the vote . As of 2006 , there are 72 women members in the Assembly . Members of the National Assembly are
elected by the people in competitive multi-party elections , to be held at most five years apart on universal adult franchise . To be a member of electoral
college , according to Article 62 of the Constitution , candidates must be citizens of Pakistan and not less than 18 years of age . 2013 election ( edit ) Main
article : Pakistani general election , 2013 Results of the Pakistani general election ,
</item 6>

<item 7>
Pakistan’s 14th National Assembly was the Parliament’s lower house, with 332 seats and three vacant. Speaker Ayaz Sadiq and Deputy Speaker Javed Abbasi were
from PML-N; Shahid Khaqan Abbasi led the House, and PPP’s Khurshid Shah led the opposition. The government coalition held 209 seats, led by PML-N (188);
opposition parties held 130, led by PPP (47). Seats included Punjab 183, S
</item 7>

<item 8>
In Pakistan’s 2013 general election, PML-N led with 14.87 million votes (32.77%) and 189 National Assembly seats, including reserved seats. PTI won 7.68 million
votes (16.92%) and 35 seats; PPP won 6.91 million (15.23%) and 42 seats. MQM and JUI-F won 19 and 11 elected seats, respectively. Independents received 5.88
million votes (12
</item 8>

<item 9>
National Assembly of Pakistan
Education institutions Feudalism Gender discrimination Healthcare hospitals Human rights LGBT Marriage Media Naming List of Pakistanis Prostitution Religion
Social clubs Time Urbanisation Women Demographics Diaspora Ethnicity Immigration Languages Urdu Arts Architecture Cinema films Dance Festivals Folklore
Literature Mushaira Music Philosophy Textiles Theatre Lifestyle Clothing Shalwar kameez Mehndi Cuisine Etiquette Gun culture Nationalism flags public holidays
songs symbols Sports Athletics Baseball Boxing Cricket Cycling Field hockey Football Gilli - danda Golf Kabaddi Motorsport Marathon ( Lahore ) Olympics
Paralympics Polo Rugby Squash Swimming Tennis Places Botanical gardens Cemeteries Churches Forts Gurdwaras Hindu temples Libraries Mausolea and shrines Mosques
Museums Parks Stadiums World Heritage Sites Zoos Portal Commons ( hide ) Constituencies of National Assembly of Pakistan National Assembly seats by Province
National Assembly constituencies from Khyber Pakhtunkhwa ( NA - 1 to NA - 35 ) NA - 1 ( Peshawar - I ) NA - 2 ( Peshawar - II ) NA - 3 ( Peshawar - III ) NA - 4
( Peshawar - IV ) NA - 5 ( Nowshera -
</item 9>

<item 10>
National Assembly of Pakistan
( 32 ) MQM ( 24 ) JI ( 4 ) PkMAP ( 3 ) ANP ( 2 ) PML -- Q ( 2 ) AJIP ( 1 ) AML ( 1 ) APML ( 1 ) BNP ( 1 ) PML -- Z ( 1 ) QWP ( 1 ) Ind ( 10 ) Elections Voting
system Mixed member majoritarian ( First past the post for most seats , 60 seats reserved for women and 10 seats reserved for religious minorities by
proportional representation ) Last election 11 May 2013 Meeting place Parliament House , Islamabad Website www.na.gov.pk The Pakistani National Assembly ( Urdu
: قومی اسمبلئ پاکستان ‬ ‎ -- Qaumī Asimbli'e Pākistān ) ; is the lower house of the bicameral Majlis - e-Shura , which also comprises the President of Pakistan
and Senate ( upper house ) . The National Assembly and the Senate both convene at Parliament House in Islamabad .
</item 10>

<item 11>
National Assembly of Pakistan
The Public Accounts Committee has a special role to review the report of the Auditor General . Senate , the upper house of the Parliament , has equal
representation from the federating units balancing the provincial inequality in the National Assembly , where the number of members is based on population of
the provinces . The Senate 's role is to promote national cohesion and harmony , and work as a stabilizing factor of the federation . The Senate numbers a total
of 104 members who serve six - year terms which are alternated so that half the senators are up for re-election by the electoral college every three years . The
National Assembly consists of 332 members . The Constitution empowers the President to dissolve the National Assembly , but the Senate is not subject to
dissolution . Only the Parliament can amend the Constitution , by two - thirds majority vote separately in each House . Members of National Assembly ( edit )
See also : List of Pakistan National Assembly Seats Qualifications ( edit ) The Constitution of Pakistan lists a number of requirements for members of the
National Assembly in Article 62 .
</item 11>

<item 12>
National Assembly of Pakistan
The constitution also details a number of disqualifications in Article 63 , which include mental instability , insolvency , criminal conviction and accepting
dual - citizenship or relinquishing their Pakistani nationality , among others . Furthermore , an individual would stand disqualified if he or she is found to
have opposed Pakistan 's ideology or worked against the integrity of the country , after its establishment in 1947 . Tenure ( edit ) The National Assembly is
elected for a five - year term on the basis of adult franchise and one person , one vote . The tenure of a Member of the National Assembly is for the duration
of the House , or sooner , in case the Member dies or resigns . The tenure of the National Assembly also comes to an end if dissolved on the advice of the Prime
Minister or by the President in his discretion under the Constitution . Under the 1973 Constitution , a member of Parliament may not hold the office of the
Prime Minister more than twice . In the 1990s , Benazir Bhutto and Nawaz Shareef proposed a bill to amend the 1973 constitution to allow a Member to serve a
third term as Prime Minister .
</item 12>

<item 13>
National Assembly of Pakistan
Pakistani general election , 2013 ( for the 14th National Assembly ) was held on May 11 , 2013 . Members of 14th National Assembly took oath on June 1 , 2013 .
Contents ( hide ) 1 History 2 Powers 3 Members of National Assembly 3.1 Qualifications 3.2 Tenure 4 Speaker and Deputy Speaker 5 Sessions 6 Procedure 6.1
Constitutional role 6.2 Legislative procedures 7 Leaders 7.1 Leader of the House 7.2 Leader of the Opposition 8 Committees 9 Composition and elections 10 2013
election 10.1 Results of the Pakistani general election , 2013 11 Dissolution 12 Seat distribution 13 See also 14 Notes 15 External links History ( edit )
Pakistan This article is part of a series on the politics and government of Pakistan Constitution Parliament ( show ) Senate Chairman : Raza Rabbani Deputy
Chairman : Abdul Ghafoor Haideri National Assembly Speaker : Sardar A. Sadiq Deputy Speaker : Murtaza Javed Abbasi Government ( show ) President ( list )
Mamnoon Hussain Prime Minister ( list )
</item 13>

<item 14>
Pakistan’s 14th National Assembly was elected in the general election held on May 11, 2013, and its members took their oaths on June 1. The article outlines the
Assembly’s constitutional and legislative powers, membership qualifications and tenure, leadership, committees, sessions, election results, seat distribution,
and eventual dissolution. It names Sardar A. Sadiq as Speaker and Murtaza Javed Abbasi as Deputy Speaker.
</item 14>

<item 15>
Pakistan’s National Assembly is the lower house of the bicameral Majlis-e-Shura, alongside the Senate and President. It meets with the Senate at Parliament
House in Islamabad. Elections use a mixed-member majoritarian system: most seats are filled by first-past-the-post, while 60 women’s seats and 10
religious-minority seats are allocated proportionally. The last election was held on 11 May 2013. The listed party representation includes MQM (24), JI
</item 15>

<item 16>
National Assembly of Pakistan
631 0.47 % 0 9 National Peoples Party 197,829 0.44 % 0 10 Pakistan Muslim League ( Q ) 1,409,905 3.11 % 0 0 11 Awami National Party 453,057 1.00 % 0 0 12 Qaumi
Watan Party ( Sherpao ) 46,574 0.10 % 0 0 13 Pakistan Muslim League ( Z ) 128,510 0.28 % 0 0 14 National Party 61,148 0.13 % 0 0 15 Awami Muslim League Pakistan
93,046 0.20 % 0 0 16 Awami Jamhuri Ittehad Pakistan 71,175 0.16 % 0 0 17 Balochistan National Party 63,979 0.14 % 0 0 18 All Pakistan Muslim League 54,231 0.12
% 0 0 19 Independents 5,880,658 12.96 % 27 8 0 0 8 Total 45,388,
</item 16>

<item 17>
National Assembly of Pakistan
The National Assembly and the Senate both convene at Parliament House in Islamabad . The National Assembly is a democratically elected body consisting of a
total of 332 members who are referred to as Members of the National Assembly ( MNAs ) , of which 272 are directly elected members and 70 reserved seats for
women and religious minorities . A political party must secure 172 seats to obtain and preserve a majority . Members are elected through the first - past - the
- post system under universal adult suffrage , representing electoral districts known as National Assembly constituencies . According to the constitution , the
70 seats reserved for women and religious minorities are allocated to the political parties according to their proportional representation . Each National
Assembly is formed for a five - year term , commencing from the date of the first sitting , after which it is automatically dissolved . Currently the National
Assembly can not be dissolved by the President of Pakistan , it is dissolved by the Prime Minister of Pakistan . Election for 13th National Assembly was held on
18 February 2008 . On March 17 , 2013 13th National Assembly was dissolved on completion of its five - year term under Article 52 of the Constitution .
</item 17>

<item 18>
National Assembly of Pakistan
( Awaran - cum - Lasbela ) NA - 271 ( Kharan - cum - Panjgur ) NA - 272 ( Kech - cum - Gwadar ) Election Commission of Pakistan Lower houses of national
legislatures Federal Argentina Australia Austria Belgium Bosnia and Herzegovina Brazil Canada Ethiopia Germany India Malaysia Mexico Nepal Nigeria Pakistan
Russia Somalia South Sudan Sudan Switzerland United States Unitary Afghanistan Algeria Antigua and Barbuda Bahamas Bahrain Barbados Belarus Belize Bhutan
Bolivia Burundi Cambodia Cameroon Central African Republic Chile Colombia Democratic Republic of the Congo Republic of the Congo Czech Republic Dominican
Republic Equatorial Guinea France Gabon Grenada Haiti Indonesia Ireland Italy Ivory Coast Jamaica Japan Jordan Kazakhstan Kenya Lesotho Liberia Madagascar
Mauritania Morocco Myanmar Namibia Netherlands New Zealand Oman Palau Paraguay Philippines Poland Romania Rwanda Saint Lucia Slovenia South Africa Spain
Swaziland Tajikistan Trinidad and Tobago United Kingdom Uruguay Uzbekistan Zimbabwe Dependent and other territories American Samoa Bermuda Isle of Man Northern
Mariana Islands Puerto Rico Non-UN states Somaliland Related Bicameralism Unicameralism List of legislatures by country National upper houses National bicameral
legislatures National unicameral legislatures ISNI : 0000 0004
</item 18>

<item 19>
The material surveys Pakistan’s National Assembly, its constituencies, constitutional role, membership rules, leadership, legislation, sessions and dissolution.
It covers the 2013 election and 14th Assembly, elected and reserved seats, party standings, and parliamentary history from Jinnah’s Constituent Assembly. It
also summarizes the national anthem, Pakistan’s government and history, and related society, geography and economy. Some excerpts are incomplete or
inconsistent.
</item 19>

<item 20>
National Assembly of Pakistan
( Karachi - XIII ) NA - 252 ( Karachi - XIV ) NA - 253 ( Karachi - XV ) NA - 254 ( Karachi - XVI ) NA - 255 ( Karachi - XVII ) NA - 256 ( Karachi - XVIII ) NA -
257 ( Karachi - XIX ) NA - 258 ( Karachi - XX ) National Assembly constituencies from Balochistan ( NA - 259 to NA - 272 ) NA - 259 ( Quetta ) NA - 260 ( Quetta
- cum - Chagai - cum - Mastung ) NA - 261 ( Pishin - cum - Ziarat ) NA - 262 ( Killa Abdullah ) NA - 263 ( Loralai ) NA - 264 ( Zhob - cum - Killa Saifullah )
NA - 265 ( Sibi - cum - Kohlu - cum - Dera Bugti ) NA - 266 ( Nasirabad ) NA - 267 ( Kachhi ) NA - 268 ( Kalat - cum - Mastung ) NA - 269 ( Khuzdar ) NA - 270 (
Awaran - cum - Lasbela ) NA - 271 ( Kharan -
</item 20>
=== END ITEM id=9a7b8ca5bc70ed9a ===

=== ITEM id=6276e6f4a5a63b52 ===
Gold sentences and facts:
Sentence 0: A UCC - 1 financing statement ( an abbreviation for Uniform Commercial Code - 1 ) is a legal form that a creditor files to give notice that it has or may have an interest in the personal property of a debtor ( a person who owes a debt to the creditor as typically specified in the agreement creating the debt ) . This form is filed in order to `` perfect '' a creditor 's security interest by giving public notice that there is a right to take possession of and sell certain assets for repayment of a specific debt with a certain priority . Such notices of sale are often found in the local newspapers . Once the form has been filed , the creditor establishes a relative priority with other creditors of the debtor . This process is also called `` perfecting the security interest '' in the property , and this type of loan is a secured loan . A financing statement may also be filed in the real estate records by a lessor of fixtures to establish the priority of the lessor 's rights against a holder of a mortgage or other lien on the real property . The creditor 's rights against the debtor and the lessor 's rights against the lessee are based on the credit documents and the lease , respectively , and not the financing statement .
  Fact 0.0: A UCC-1 financing statement is a legal form.
  Fact 0.1: UCC-1 is an abbreviation for Uniform Commercial Code-1.
  Fact 0.2: A creditor files a UCC-1 financing statement to give notice that it has or may have an interest in the personal property of a debtor.
  Fact 0.3: A debtor is a person who owes a debt to the creditor, as typically specified in the agreement creating the debt.
  Fact 0.4: A financing statement is filed to perfect a creditor's security interest.
  Fact 0.5: The filing gives public notice that there is a right to take possession of and sell certain assets for repayment of a specific debt, with a certain priority.
  Fact 0.6: Such notices of sale are often found in local newspapers.
  Fact 0.7: Once the form has been filed, the creditor establishes a relative priority with other creditors of the debtor.
  Fact 0.8: Perfecting the security interest is also called perfecting the security interest in the property.
  Fact 0.9: This type of loan is a secured loan.
  Fact 0.10: A financing statement may also be filed in the real estate records by a lessor of fixtures.
  Fact 0.11: The real estate filing establishes the lessor's priority against a holder of a mortgage or other lien on the real property.
  Fact 0.12: The creditor's rights against the debtor are based on the credit documents, not the financing statement.
  Fact 0.13: The lessor's rights against the lessee are based on the lease, not the financing statement.
Sentence 1: The financing statement is generally filed with the office of the state secretary of state , in the state where the debtor is located - for an individual , the state where the debtor resides , for most kinds of business organizations the state of incorporation or organization . Many states have a state agency that operates under the secretary of state , which is tasked with overseeing business organizations and activities , including receipt of financing statements . However , an exception exists if the collateral is something that is tied to a particular piece of real property , such as timber , mineral rights , or fixtures . In that case , the filing must be made in the county where the property is located , usually in the recording office or county court , because that is where third parties are most likely to search for such record .
  Fact 1.0: The financing statement is generally filed with the office of the state secretary of state.
  Fact 1.1: The financing statement is generally filed in the state where the debtor is located.
  Fact 1.2: For an individual, the state where the debtor is located is the state where the debtor resides.
  Fact 1.3: For most kinds of business organizations, the state where the debtor is located is the state of incorporation or organization.
  Fact 1.4: Many states have a state agency that operates under the secretary of state.
  Fact 1.5: That state agency is tasked with overseeing business organizations and activities, including receipt of financing statements.
  Fact 1.6: An exception exists if the collateral is tied to a particular piece of real property, such as timber, mineral rights, or fixtures.
  Fact 1.7: In that exception case, the filing must be made in the county where the property is located.
  Fact 1.8: In that exception case, the filing is usually made in the recording office or county court.
  Fact 1.9: Third parties are most likely to search for such a record in that county.

Retrieved items:
<item 1>
Ownership
A structured group duly constituted as an entity under law may still not protect members from being personally liable for each other 's actions . Court
decisions against the entity itself may give rise to unlimited personal liability for each and every member . An example of this situation is a professional
partnership ( e.g. law practice ) in some jurisdictions . Thus , being a partner or owner in a group may give little advantage in terms of share ownership while
producing a lot of risk to the partner , owner or participant . Sharing gains ( edit ) At the end of each financial year , accounting rules determine a surplus
or profit , which may be retained inside the entity or distributed among owners according to the initial setup intent when the entity was created . For public
corporations , common shareholders have no right to receive any of the profit . Entities with a member focus will give financial surplus back to members
according to the volume of financial activity that the participating member generated for the entity . Examples of this are producer cooperatives , buyer
cooperatives and participating whole life policyholders in both mutual and share - capital insurance companies . Entities with share voting rights that depend
on financial capital distribute surplus among shareholders without regard to any other contribution to the entity .
</item 1>

<item 2>
Ownership
A legal entity is a legal construct through which the law allows a group of natural persons to act as if it were an individual for certain purposes . Some duly
incorporated entities may not be owned by individuals nor by other entities ; they exist without being owned once they are created . Not being owned , they can
not be bought and sold . Mutual life insurance companies , credit unions , foundations and cooperatives , not for profit organizations , and public corporations
are examples of this . No person can purchase the company , as their ownership is not legally available for sale , neither as shares nor as a single whole .
Intellectual property ( edit ) Main article : Intellectual property Intellectual property ( IP ) refers to a legal entitlement which sometimes attaches to the
expressed form of an idea , or to some other intangible subject matter . This legal entitlement generally enables its holder to exercise exclusive rights of use
in relation to the subject matter of the IP . The term intellectual property reflects the idea that this subject matter is the product of the mind or the
intellect , and that IP rights may be protected at law in the same way as any other form of property .
</item 2>

<item 3>
UCC-1 financing statement
However , an exception exists if the collateral is something that is tied to a particular piece of real property , such as timber , mineral rights , or fixtures
. In that case , the filing must be made in the county where the property is located , usually in the recording office or county court , because that is where
third parties are most likely to search for such record . In the case of a loan secured by personal property collateral , the filing of a financing statement
gives notice of a lien against the property so that other lenders or buyers of the personal property will know of the security interest . In the case of a
filing of a financing statement by a lessor of fixtures , the filing of the financing statement gives notice of the lessor 's interests to others who acquire an
interest in the real property and related fixtures . The financing statement does not create a lien nor does it create any additional rights against a lessee in
favor of a lessor , the filing of a financing statement just gives notice of whatever rights the creditor or lessor have under their loan documents or lease ,
respectively .
</item 3>

<item 4>
IRS penalties
Jump up ^ 26 USC 6651 ( a ) ( 1 ) . Jump up ^ IRC § 6651 ( a ) ( 1 ) Jump up ^ IRC § 6651 ( a ) ( 2 ) Jump up ^ `` 1040 ( 2015 ) '' . Internal Revenue Service .
Retrieved June 28 , 2016 . Jump up ^ 26 USC 6662 . Jump up ^ 26 USC 6721 . Jump up ^ 26 CFR 301 - 6721 - 1 ( a ) ( 2 ) ( ii ) . Jump up ^ 26 USC 6698 . Jump up
^ 26 USC 6699 . Jump up ^ Technically , the Form 1120S is an income tax return , not an information return . Jump up ^ 26 USC 3101 - 3406 . Jump up ^ 26 USC
6672 . Jump up ^ 26 USC 3504 . Jump up ^ See , e.g. , United States v. St. Clair , 45 Amer . Fed . Tax Rep.
</item 4>

<item 5>
UCC-1 financing statement
A financing statement may also be filed in the real estate records by a lessor of fixtures to establish the priority of the lessor 's rights against a holder of
a mortgage or other lien on the real property . The creditor 's rights against the debtor and the lessor 's rights against the lessee are based on the credit
documents and the lease , respectively , and not the financing statement . Pursuant to the standards set forth in the UCC , at 9 - 503 and 9 - 504 , the
financing statement need only contain three pieces of information : the debtor 's name and address the creditor 's name and address an indication of the
collateral , `` whether or not it is specific , if it reasonably identifies what is described . '' ( UCC 9 - 108 ) The financing statement is generally filed
with the office of the state secretary of state , in the state where the debtor is located - for an individual , the state where the debtor resides , for most
kinds of business organizations the state of incorporation or organization . Many states have a state agency that operates under the secretary of state , which
is tasked with overseeing business organizations and activities , including receipt of financing statements .
</item 5>

<item 6>
United Kingdom corporation tax
Individuals could set off the tax credit against their income tax liability . On introduction , ACT was set at 30 % of the gross dividend ( the actual amount
paid plus the tax credit ) . If a company made a £ 70 dividend payment to an individual , the company would pay £ 30 of advance corporation tax . The
shareholder would receive the £ 70 cash payment , plus a tax credit of £ 30 ; thus , the individual would be deemed to have earned £ 100 , and to have already
paid tax of £ 30 on it . The ACT paid by the company would be deductible against its final `` mainstream '' corporation tax bill . To the extent that the
individual 's tax on the dividend was less than the tax credit -- for example , if his income was too low to pay tax ( below £ 595 in 1973 -- 1974 ) -- he would
be able to reclaim some or all of the £ 30 tax paid by the company .
</item 6>

<item 7>
IRS penalties
Clair , 45 Amer . Fed . Tax Rep. 2d 80 - 1528 , 80 - 1 U.S. Tax Cas . ( CCH ) ¶ 9364 , ( N.D. Texas 1980 ) , in which the court upheld seizure of the taxpayer
's personal residence for failure to pay over withholding taxes payable by the company . Jump up ^ 26 USC 6038 . Jump up ^ 26 USC 6038A . Jump up ^ 26 USC 6689
. Jump up ^ 26 USC 6677 . Jump up ^ 26 USC 6038B . Jump up ^ Subtitle D of 26 USC . Jump up ^ Manufacturers Taxes , IRS Jump up ^ 26 USC 4971 - 4980G Jump up ^
26 USC 4911 , 4912 and 26 USC 4940 - 4948 . Jump up ^ 26 USC 7301 - 7328 . Jump up ^ 26 USC 7201 - 7217 . Jump up ^ 26 USC 6702 26 USC 6673 .
</item 7>

<item 8>
IRS penalties
U.S. corporations more than 25 % owned , directly or indirectly , by foreign persons must file Form 5472 to report such ownership and all transactions with
related parties . Failure to timely file carries a $10,000 penalty per required form . This penalty may be increased by $10,000 per month per form for continued
failure to file . In addition , taxpayers who fail to report changes in foreign taxes used as credits against Federal income tax may be subject to penalties .
U.S. citizen or resident taxpayers ( including entities ) who are beneficiaries of a foreign trust or make transfers of property to a foreign trust must report
information about the transfer and the trust or corporation . Failure to timely report on Form 3520 or Form 3520 - A may result in penalties of up to 35 % .
Similar transferors to foreign corporations failing to file Form 926 may face penalties of 10 % of the value of the transfer , up to $100,000 . Excise taxes as
penalties ( edit ) Federal excise taxes are imposed on a variety of goods and services . Some of these taxes require purchase of tax stamps or other evidence of
advance payment of tax .
</item 8>

<item 9>
UCC-1 financing statement
References ( edit ) Jump up ^ http://www.findlegalforms.com/articles/form-encyclopedia/what-is-a-ucc1-financing-statement Jump up ^
http://biztaxlaw.about.com/od/glossaryu/g/ucc1statement.htm Retrieved from ``
https://en.wikipedia.org/w/index.php?title=UCC-1_financing_statement&oldid=803697764 '' Categories : Uniform Commercial Code Legal terminology Hidden categories
: Articles needing additional references from October 2014 All articles needing additional references Talk About Wikipedia Add links This page was last edited
on 4 October 2017 , at 02 : 00 . About Wikipedia
</item 9>

<item 10>
UCC-1 financing statement
UCC - 1 financing statement - wikipedia UCC - 1 financing statement Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( October 2014 ) ( Learn how and
when to remove this template message ) A UCC - 1 financing statement ( an abbreviation for Uniform Commercial Code - 1 ) is a legal form that a creditor files
to give notice that it has or may have an interest in the personal property of a debtor ( a person who owes a debt to the creditor as typically specified in the
agreement creating the debt ) . This form is filed in order to `` perfect '' a creditor 's security interest by giving public notice that there is a right to
take possession of and sell certain assets for repayment of a specific debt with a certain priority . Such notices of sale are often found in the local
newspapers . Once the form has been filed , the creditor establishes a relative priority with other creditors of the debtor . This process is also called ``
perfecting the security interest '' in the property , and this type of loan is a secured loan .
</item 10>
=== END ITEM id=6276e6f4a5a63b52 ===

=== ITEM id=3079026b03718112 ===
Gold sentences and facts:
Sentence 0:  He is mainly known for his spells at Real Sociedad where his offensive partnership with Nihat Kahveci was one of the best in Spain.
  Fact 0.0: He is mainly known for his spells at Real Sociedad.
  Fact 0.1: His offensive partnership with Nihat Kahveci at Real Sociedad was one of the best in Spain.
Sentence 1: Nihat Kahveci (born 23 November 1979) is a Turkish former footballer who played as a forward.
  Fact 1.0: Nihat Kahveci was born on 23 November 1979.
  Fact 1.1: Nihat Kahveci is a Turkish former footballer.
  Fact 1.2: Nihat Kahveci played as a forward.

Retrieved items:
<item 1>
Sport Mundi Tournament
The Sport Mundi Tournament is a Spanish pre-season women's football invitational charitable tournament held every August in Irun since 2005.

 It is contested by four teams, usually including regional powerhouses Athletic Bilbao and Real Sociedad.

 Athletic is the most successful team in the competition with four titles, followed by Levante UD and Real Sociedad with two each.
</item 1>

<item 2>
Dimitrije Đorđević (historian)
Dimitrije "Mita" Đorđević (Serbian: Димитрије Ђорђевић ; 27 February 1922 – 5 March 2009) was a widely published historian of Modern European history,
especially of the Balkans.

 Đorđević was born in Belgrade to a prominent Serbian family.

 When he was a law student, the Germans invaded Yugoslavia during World War II and he joined the resistance movement of Dragoljub Mihailovic.

 Đorđević was captured by the Germans and was imprisoned, ultimately in Mauthausen-Gusen concentration camp in Austria.

 He survived the war, but was in turn imprisoned by the communist regime in post World War II Yugoslavia.

 After he was pardoned and released, Đorđević was eventually allowed to commence study at the University of Belgrade, where he was a student of Vaso Čubrilović
(one of the members of the Young Bosnia who conspired to assassinate Franz Ferdinand which led to the outbreak of World War I).
</item 2>

<item 3>
Real Sociedad
Real Sociedad de Fútbol, S.A.D., more commonly referred to as Real Sociedad (] ; "Royal Society") or La Real, is a Spanish football club based in the city of
San Sebastián, Basque Country, founded on 7 September 1909.

 It plays its home matches at the 32,000-capacity Anoeta Stadium.

 Real Sociedad won the Liga title in 1980–81 and 1981–82, and last finished runners-up in 2002–03.

 The club has also won the Copa del Rey twice, in 1909 and 1987.

 It contests the Basque derby against rivals Athletic Bilbao.

 Real Sociedad were founder members of La Liga in 1928, and its longest spell in the top flight was for 40 seasons, from 1967 to 2007.
</item 3>

<item 4>
Adnan Januzaj
Adnan Januzaj (] ; born 5 February 1995) is a Belgian professional footballer who plays as a winger for Spanish club Real Sociedad.

 Born and raised in Brussels, he began his career with Anderlecht before joining Manchester United in 2011 at the age of 16.

 Januzaj broke into the Manchester United first-team under manager David Moyes during the 2013–14 season, but struggled for opportunities under Moyes'
successors Louis van Gaal and José Mourinho, and had loan spells at Borussia Dortmund and Sunderland before joining Real Sociedad in July 2017.

 Januzaj made his full international debut in 2014 and later that year played for Belgium at the World Cup.
</item 4>

<item 5>
Admir Čavalić
Admir Čavalić is the Director of Association "Multi", a non-profit organization dedicated to promoting libertarian ideals in Bosnia and Herzegovina.

 "Multi" is the first non-profit organization registered in Bosnia and Herzegovina that advocates libertarian ideas.

 Čavalić is the director of OPEN Fest, biggest libertarian festival in Europe.

 Čavalić also works at Faculty of Economics University of Tuzla, as an assistant teacher.

 Čavalić with Dženan Smajić wrote "Islam and Free Market" in 2014.

 The book, that was published in Bosnian, provides arguments for Islam's connection with the ideas of economic liberalism.

 Čavalić made first bosnian documentary about economics, titled "Economy".
</item 5>

<item 6>
Lippo Hertzka
Lippo Hertzka (19 November 1904 – 14 March 1951) was a Hungarian football player and manager.

 He played for Essener Turnerbund, MTK Budapest and Real Sociedad.

 After retiring, he coached seven teams, including Real Sociedad and Real Madrid, a team which he coached for 2 years (1930–1932) and led to an undefeated La
Liga championship during the 1931-32 season, which meant the first La Liga title for the "white" squad.

 He also won two league titles in Portugal for Benfica.
</item 6>

<item 7>
Ivan Toplak
Ivan Toplak (Serbian Cyrillic: Ивaн Toплaк; born September 21, 1931 in Belgrade) is a former Yugoslavian football player and manager.

 He earned 1 cap for Yugoslavia.

 He started his career at Branik in Maribor, where his family moved in 1943 from Belgrade.
</item 7>

<item 8>
Nihat Kahveci
Nihat Kahveci (born 23 November 1979) is a Turkish former footballer who played as a forward.
</item 8>

<item 9>
Magnus Johansson was a Swedish defender, 1992 Olympian and one-cap international; Ivan Toplak was a Yugoslav player and manager with one cap. Canadian Ostap
Steckiw scored on his sole international appearance and served in the Ukrainian Insurgent Army. Finnish Esko Malm played for and managed Haka and led Finland.
Hungarian Lippo Hertzka coached Real Madrid to its first unbeaten La Liga title and won two Portuguese titles with Benfica. Spanish player José
</item 9>

<item 10>
Dimitrije Đorđević (historian)
Đorđević was awarded his doctorate in 1962.

 In 1970, Đorđević took up a position as a Full Professor of History at the University of California, Santa Barbara, joining a strong faculty in European
History including Joachim Remak, Leonard Marsak, and C. Warren Hollister.

 He was elected a member of the Serbian Academy of Science and Arts in 1985.

 A popular undergraduate lecturer and graduate mentor at the University of California, Santa Barbara, in 1992 many of his former students contributed to his
"Festschrift" entitled "Scholar, Patriot, Mentor: Historical Essays in Honor of Dimitrije Djordjevic".

 In retirement, Đorđević published his autobiography, "Scars and Memory: Four Lives in One Lifetime", describing his World War II and post World War II
experiences.

 Professor Đorđević died in Santa Barbara on March 5, 2009.
</item 10>

<item 11>
2015 Macedonian Football Supercup
The 2015 Macedonian Supercup was the 3rd Macedonian Football Supercup, an annual Macedonian football match played between the winners of the previous season's
First League and Macedonian Cup.

 The game will be played between Rabotnički, who beat Teteks to win the 2015 Macedonian Cup Final, and Vardar, champions of the 2014–15 First League.

 It was played at Philip II Arena, Skopje and was won by Vardar by 4–3 on penalties after the match was ended 1–1 after the regular and extra time.
</item 11>

<item 12>
Real Sociedad Femenino
Real Sociedad Femenino is the women's football section of Real Sociedad de Fútbol.

 Founded in 2004
</item 12>

<item 13>
Darko Kovačević
Darko Kovačević (] ; Serbian Cyrillic: ; born 18 November 1973) is a Serbian former footballer who played as a forward.

 He began his career in Serbia with Proleter Zrenjanin and subsequently played for Red Star Belgrade, with whom he won a Yugoslav League title and two Yugoslav
Cups.

 His prolific performances earned him a move to Premier League side Sheffield Wednesday, although his time in England was less successful.

 He is mainly known for his spells at Real Sociedad where his offensive partnership with Nihat Kahveci was one of the best in Spain.

 Kovačević also had positive spells with Italian club Juventus and Greek side Olympiacos.

 At international level, he represented Yugoslavia at the 1998 FIFA World Cup and at UEFA Euro 2000.
</item 13>

<item 14>
2013–14 Real Sociedad season
The 2013–14 season was Real Sociedad's 67th season in La Liga.

 Real Sociedad finished 7th in the league and reached the semifinals of the Copa del Rey.

 The Basque failed to make it out of the group stages of the UEFA Champions League.
</item 14>

<item 15>
The 2015 Macedonian Supercup ended 1–1 after extra time; Vardar beat Rabotnički 4–3 on penalties. American defenseman Zach Bogosian, drafted third overall in
2008, played for Buffalo and represented the U.S. in 2009. Davos’s Vaillant Arena hosts HC Davos and the annual Spengler Cup, founded in 1923. The 1992 final:
Canada defeated Färjestad
</item 15>

<item 16>
The material compiles tennis results and player biographies. Sherwood Stewart and Ferdi Taygan won the 1982 French Open doubles and finished runner-up at the
Volvo Masters and U.S. Pro Indoor; Stewart later partnered others. Jorge Lozano, a Mexican doubles No. 4, won nine doubles titles, including two French Open
mixed doubles crowns, and captained Mexico’s Davis Cup team. Brazilian Carlos Fernandes reached the 1961 French Open quarterfinals. Argentine Javier Fr
</item 16>

<item 17>
C.D. Real Sociedad
Club Deportivo Real Sociedad, commonly known as Real Sociedad (] ), is a Honduran football club based on Tocoa, Colón, Honduras.
</item 17>

<item 18>
Katarina Ivanovska
Katarina Ivanovska (Macedonian: Катарина Ивановска ; born 18 August 1988) is a Macedonian model and actress.

 She began her modeling career in 2004, appearing at Milan Fashion Week after winning the Look Models International model search in Macedonia.

 In December, 2004, she appeared in a pictorial for "Elle" magazine and has also appeared in "Citizen K", "Stiletto" and the Italian and Russian "Vogue".

 She has been featured on the covers of "Diva" and "Maxima" magazines and in advertisements for D&G in 2006.

 She is considered the most successful Macedonian model.

 In 2010, Ivanovska appeared in Serbian "Elle" magazine.

 In 2011 she signed a contract for advertising Victoria's Secret products.

 In 2011 she got her first acting job in the Macedonian World War II film, "The Third Half", landing the lead role of a young Jewish girl named Rebecca.
</item 18>

<item 19>
Gordon Burns: Scottish ex-player and Troon manager; played for Ayr. Jack Charlton: England’s 1966 World Cup-winning defender, Leeds legend and record
appearance-holder; Bobby’s brother. Barry Murphy: Irish international, one cap under Charlton. Adnan Januzaj: Belgian winger at Real Sociedad; former Manchester
United player and 2014 World Cup participant. Arthur Milton: England footballer and cricketer, with six Test caps. Leatherbarrow, McC
</item 19>

<item 20>
José Antonio Santamaría Mikel Vaqueriza
José Antonio Santamaría Mikel Vaqueriza (born 16 March 1946 in San Sebastián, Guipúzcoa, Spain; died 19 January 1993) was a Spanish footballer.

 During his career as a professional footballer, Santamaría played for SD Eibar (1963 to 1964), Real Sociedad (1964 to 1967), Real Sociedad (1967 to 1971),
Hercules CF (1971 to 1974) finishing his career at CE Sabadell FC (1974 to 1975).

 After retiring from football he had a career as an entrepreneur in the hospitality sector.

 He was killed in an attack committed by ETA in 1993.
</item 20>
=== END ITEM id=3079026b03718112 ===

=== ITEM id=fe6a257b197aaf02 ===
Gold sentences and facts:
Sentence 0: Philippe Petit ( French pronunciation : ​ ( filip pəti ) ; born 13 August 1949 ) is a French high - wire artist who gained fame for his high - wire walk between the Twin Towers of the World Trade Center in New York City , on the morning of August 7 , 1974 as well as his high wire walk between the Notre Dame cathedral in Paris , 1971 . For his unauthorized feat 400 metres ( 1,000 feet ) above the ground -- which he referred to as `` le coup '' -- he rigged a 200 - kilogram ( 440 - pound ) cable and used a custom - made 8 - metre ( 30 - foot ) long , 25 - kilogram ( 55 - pound ) balancing pole . He performed for 45 minutes , making eight passes along the wire . The following week , he celebrated his 25th birthday . All charges were dismissed in exchange for him doing a performance in Central Park for children .
  Fact 0.0: Philippe Petit is French.
  Fact 0.1: Philippe Petit was born on 13 August 1949.
  Fact 0.2: Philippe Petit is a high-wire artist.
  Fact 0.3: Philippe Petit gained fame for his high-wire walk between the Twin Towers of the World Trade Center in New York City.
  Fact 0.4: Philippe Petit's Twin Towers walk took place on the morning of 7 August 1974.
  Fact 0.5: Philippe Petit made a high-wire walk between the Notre Dame cathedral in Paris in 1971.
  Fact 0.6: Philippe Petit's feat was unauthorized.
  Fact 0.7: Philippe Petit's feat took place 400 metres (1,000 feet) above the ground.
  Fact 0.8: Philippe Petit referred to the feat as 'le coup'.
  Fact 0.9: Philippe Petit rigged a 200-kilogram (440-pound) cable.
  Fact 0.10: Philippe Petit used a custom-made balancing pole.
  Fact 0.11: The balancing pole was 8 metres (30 feet) long.
  Fact 0.12: The balancing pole weighed 25 kilograms (55 pounds).
  Fact 0.13: Philippe Petit performed for 45 minutes.
  Fact 0.14: Philippe Petit made eight passes along the wire.
  Fact 0.15: Philippe Petit celebrated his 25th birthday the following week.
  Fact 0.16: All charges against Philippe Petit were dismissed.
  Fact 0.17: The charges were dismissed in exchange for Philippe Petit doing a performance in Central Park for children.

Retrieved items:
<item 1>
Philippe Petit
MSA - The Man Who Walked Between The Towers . Co-produced by Michael Sporn Animation and Weston Woods Studios Philippe Petit Signature visible in the 1980s
photos of Philippe Petit crossing the Twin Towers along with others Philippe Petit : The journey across the high wire , TED2012 , Filmed Mar 2012 , Posted May
2012 . Retrieved from `` https://en.wikipedia.org/w/index.
</item 1>

<item 2>
Philippe Petit
Philippe Petit - wikipedia Philippe Petit Jump to : navigation , search Philippe Petit Petit at the 81st Academy Awards in February 2009 ( 1949 - 08 - 13 ) 13
August 1949 ( age 68 ) Nemours , Seine - et - Marne , France Occupation High - wire artist Philippe Petit ( French pronunciation : ​ ( filip pəti ) ; born 13
August 1949 ) is a French high - wire artist who gained fame for his high - wire walk between the Twin Towers of the World Trade Center in New York City , on
the morning of August 7 , 1974 as well as his high wire walk between the Notre Dame cathedral in Paris , 1971 . For his unauthorized feat 400 metres ( 1,000
feet ) above the ground -- which he referred to as `` le coup '' -- he rigged a 200 - kilogram ( 440 - pound ) cable and used a custom - made 8 - metre ( 30 -
foot ) long , 25 - kilogram ( 55 - pound ) balancing pole . He performed for 45 minutes , making eight passes along the wire .
</item 2>

<item 3>
Philippe Petit
Among those who have associated with some of his projects are such artists as : Mikhail Baryshnikov , Werner Herzog , Annie Leibovitz , Miloš Forman , Volker
Schlöndorff , Twyla Tharp , Peter Beard , Marcel Marceau , Paul Auster , Paul Winter , Debra Winger , Robin Williams and Sting . Director James Signorelli
assisted with the creation of the book To Reach the Clouds ( 2002 ) , about the Twin Towers walk . In the book , Petit not only wrote about his spectacular feat
, and the events of his life which led up to it , but also expressed his feelings following the September 11 attacks during which the Twin Towers were destroyed
. He wrote that on that morning , `` My towers became our towers . I saw them collapse -- hurling , crushing thousands of lives . Disbelief preceded sorrow for
the obliteration of the buildings , perplexity descended before rage at the unbearable loss of life . ''
</item 3>

<item 4>
Philippe Petit
Petit and his crew gained entry into the towers several times and hid in upper floors and on the roofs of the unfinished buildings in order to study security
measures , in addition to analyzing the construction and identifying places to anchor the wire and cavalletti . Using his own observations , drawings , and
Moore 's photographs , Petit constructed a scale model of the towers in order to design the needed rigging to prepare for the wire walk . Working from an ID of
an American who worked in the building , Petit made fake identification cards for himself and his collaborators ( claiming that they were contractors who were
installing an electrified fence on the roof ) to gain access to the buildings . Prior to this , Petit had carefully observed the clothes worn by construction
workers and the kinds of tools they carried . He also took note of the clothing of office workers so that some of his collaborators could pose as white collar
workers . He observed what time the workers arrived and left , so he could determine when he would have roof access . As the target date of his `` coup ''
approached , he claimed to be a journalist with Metropolis , a French architecture magazine , so that he could gain permission to interview the workers on the
roof .
</item 4>

<item 5>
Philippe Petit
The Port Authority of New York and New Jersey gave Petit a lifetime pass to the Twin Towers ' Observation Deck . He autographed a steel beam close to the point
where he began his walk . Petit 's high - wire walk is credited with bringing the Twin Towers much needed attention and even affection , as they initially had
been unpopular . Critics such as historian Lewis Mumford had regarded them as ugly and utilitarian in design , and too large a development for the area . The
Port Authority was having trouble renting out all of the office space . Mordicai Gerstein wrote and illustrated a children 's book , The Man Who Walked Between
The Towers ( 2003 ) , which won a Caldecott Medal for his art . It was adapted and produced as an animated short film by the same title , directed by Michael
Sporn and released in 2005 , which won several awards . The documentary film Man on Wire ( 2008 ) by UK director James Marsh is about Petit and his 1974 WTC
performance ; it won both the World Cinema Jury and Audience awards at the Sundance Film Festival 2008 .
</item 5>

<item 6>
Philippe Petit
The Port Authority allowed Petit to conduct the interviews , which he used as a pretext to make more observations . He was once caught by a police officer on
the roof , and his hopes to do the high - wire walk were dampened . He eventually regained the confidence to proceed . On the night of Tuesday , 6 August 1974 ,
Petit and his crew had a lucky break and got a ride in a freight elevator to the 110th floor with their equipment . They stored it just 19 steps below the roof
. In order to pass the cable across the void , Petit and his crew had settled on using a bow and arrow attached to a rope . They had to practice this many times
to perfect their technique . They first shot across a fishing line , which was attached to larger ropes , and finally to the 450 - pound steel cable . The team
was delayed when the heavy cable sank too fast , and had to be pulled up manually for hours . Petit had already identified points at which to anchor two tiranti
( guy lines ) to other points to stabilize the cable and keep the swaying of the wire to a minimum .
</item 6>

<item 7>
Philippe Petit
National Geographic Explorer Special 1994 The Man on the Wire Germany Documentary of the rigging and artistic preparations for Historischer Hochseillauf ,
Hessischer Rundfunk Television 1994 Historischer Hochseillauf Germany Live broadcast of the walk , Hessischer Rundfunk Television , directed by Sacha Arnz 1995
Mondo France Costa Gavras Productions , directed by Tony Gatlif 1995 Secrets of Lost Empires : The Incas Peru PBS / NOVA and BBC co-production , directed by
Michael Barnes 2003 The Center of the World of New York City : A Documentary Film , Episode 8 : People & Events : Philippe Petit ( 1948 - ) New York City PBS
2005 The Man Who Walked Between the Towers USA Michael Sporn Animation and Weston Woods Studios 2008 Man on Wire UK Wall to Wall / Red Box Films , directed by
James Marsh , Academy Award winning documentary 2015 The Walk US 3D biographical drama directed by Robert Zemeckis and starring Joseph Gordon - Levitt as Petit
. In culture ( edit ) The song , `` Man on Wire '' by the band 27 is a tribute to Philippe Petit .
</item 7>

<item 8>
Philippe Petit
The song , `` Sleepwalking , '' by Danish composer Ste van Holm is a tribute to Petit 's World Trade Center walk . The Low Anthem 's song , `` Boeing 737 '' ,
from their 2011 album Smart Flesh , refers to Petit 's Twin Towers walk . American rock band Incubus used a photo of Petit as the cover art for their album , If
Not Now , When ? ( 2011 ) . Colum McCann 's National Book Award - winning novel , Let the Great World Spin ( 2009 ) , features Petit 's Twin Towers walk as its
opening passage and a centrepiece to which numerous characters are connected . `` Funambulist '' , a song by American metal band Cormorant , is about his walk
between the Twin Towers . The song `` Step Out Of The Void '' by musician Howard Moss is a tribute to Philippe Petit , in the album Outside the Pale ( 2013 ) .
The song `` Man On A Wire '' by The Script on their fourth album , No Sound Without Silence , is influenced by Petit 's high - wire legacy .
</item 8>

<item 9>
Philippe Petit
22 March 2013 -- via Wall Street Journal . Jump up ^ To Reach the Clouds : My High Wire Walk Between the Twin Towers - Philippe Petit - Google Books .
Books.google.com. 2002 - 09 - 04 . ISBN 9781429921862 . Retrieved 2012 - 06 - 27 . ^ Jump up to : To Reach the Clouds : My High Wire Walk Between the Twin
Towers - Philippe Petit - Google Books . Books.google.com . Retrieved 2012 - 06 - 27 . Jump up ^ ROBERT SHERMAN , `` FESTIVALS ENDING '' , New York Times , 7
August 1993 Jump up ^ `` Edward Suzuki Profile '' . Edward.net . Archived from the original on 6 June 2012 . Retrieved 27 June 2012 . Jump up ^ `` Press
Material - Philippe Petit '' ( PDF ) . cami.com . Retrieved 2012 - 06 - 27 . Jump up ^ `` 27 - Man On Wire ( Re-Wire ) '' . YouTube . 1974 - 08 - 07 .
</item 9>

<item 10>
Philippe Petit
9 - 11 : Artists Respond feature entitled `` He Walks on Air 110 Stories High '' ( DC Comics , 2002 ) ISBN 978 - 1 - 56389 - 881 - 5 Ralph Keyes , Chancing It :
Why We Take Risks ( Little , Brown & Company , 1985 ) ISBN 0 - 316 - 49132 - 2 Angus K. Gillespie , Twin Towers : the Life of New York City 's World Trade
Center ( Rutgers University Press , 1999 ) ISBN 978 - 0 - 8135 - 2742 - 0 James Glanz and Eric Lipton , City in the Sky ( New York : Times Book , 2003 ) ISBN 0
- 8050 - 7691 - 3 Colum McCann , Let the Great World Spin ( New York : Random House , 2009 ) ISBN 978 - 0 - 8129 - 7399 - 0 Articles and interviews ( edit )
Rosenthal , Adam ( 1 September 2012 ) . `` Suspended Reading : Man on Wire , 9 / 11 and the Logic of the High - Wire . ''
</item 10>

<item 11>
Philippe Petit
Screening the Past . Hager , Emily ( 12 August 2010 ) . `` Learning to Walk in the Slippers of a High - Wire Artist '' . New York Times . Retrieved 12 August
2010 . Green , Penelope ( 21 September 2006 ) . `` A High - Wire Master Touches Down '' . New York Times . Retrieved 18 April 2008 . Higginbotham , Adam ( 19
January 2003 ) . `` On top of the world '' . London : The Guardian . Lazarovic , Sarah ( 9 January 2002 ) . `` The Daredevil in the Clouds '' . The National
Post . Tomkins , Calvin ( 5 April 1999 ) . `` Onward and Upward with the Arts , `` The Man Who Walk on Air '' `` . The New Yorker . Mason , Anthony ( 3 February
2009 ) . `` The Great Feat Of Philippe Petit , CBS Evening News : Talking With The Man Who Walked The Twin Towers '' . CBS .
</item 11>

<item 12>
Philippe Petit
The song `` Stand Up Comedy '' by U2 on their twelfth album , No Line On The Horizon , references `` The wire is stretched in between our two towers '' . Petit
was the inspiration for the 5th Anniversary 9 / 11 cover of The New Yorker magazine ( Sep. 11 , 2006 ) , `` Soaring Spirit '' , by John Mavroudis ( concept )
and Owen Smith ( art ) . That cover was named Cover of the Year by the American Society of Magazine Editors ( ASME ) . The two - part cover was a first for The
New Yorker . See also ( edit ) Harry Gardiner Dan Goodwin Ivan Kristoff Owen Quinn Alain Robert The Flying Wallendas George Willig References ( edit ) Notes (
edit ) ^ Jump up to : Lichtenstein , Grace ( 8 August 1974 ) . `` Stuntman , Eluding Guards , Walks a Tightrope Between Trade Center Towers '' . The New York
Times . Retrieved 18 April 2008 .
</item 12>

<item 13>
Philippe Petit
Besides paying tribute to those who were killed , Petit also called for a rebuilding of the towers , promising that `` When the towers again twin - tickle the
clouds , I offer to walk again , to be the expression of the builders ' collective voice . Together , we will rejoice in an aerial song of victory . ''
Notwithstanding Petit 's wishes , the Twin Towers were eventually replaced by a different complex of buildings , thus precluding the possibility of Petit ( or
anyone else ) repeating a similar feat at the World Trade Center site . Legacy and honors ( edit ) James Park Morton Interfaith Award Streb Action Maverick
Award The Byrdcliffe Award Works and performances ( edit ) Major high - wire performances ( edit ) This section does not cite any sources . Please help improve
this section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( August 2017 ) ( Learn how and when to remove this
template message ) Year Walk Location Notes 1971 Vallauris Vallauris , Alpes - Maritimes , France performance for artist Pablo Picasso 's 90th birthday Notre
Dame Cathedral Notre Dame Cathedral Paris ,
</item 13>

<item 14>
Philippe Petit
Office workers , construction crews and policemen cheered him on . Planning ( edit ) Petit conceived his `` coup '' when he was 18 , when he first read about
the proposed construction of the Twin Towers and saw drawings of the project in a magazine , which he read while sitting at a dentist 's office in 1968 . Petit
was seized by the idea of performing there , and began collecting articles on the Towers whenever he could . What was called the `` artistic crime of the
century '' took Petit six years of planning , during which he learned everything he could about the buildings and their construction . In the same period , he
began to perform high wire walking at other famous places . Rigging his wire secretly , he performed as a combination of circus act and public display . In 1971
, he performed his first such walk between the towers of the cathedral of Notre Dame de Paris , while priests were simultaneously being ordained inside the
building . In 1973 , he walked a wire rigged between the two north pylons of the Sydney Harbour Bridge , in Sydney , Australia .
</item 14>

<item 15>
Philippe Petit
The New York Times . Retrieved 18 April 2008 . Combining the cunning of a second - story man with the nerve of an Evel Knievel , a French high - wire artist
sneaked past guards at the World Trade center , ran a cable between the tops of its twin towers and tightrope - walked across it yesterday morning . ^ Jump up
to : Marsh , James ( Director ) ( 2008 ) . Man on Wire ( Documentary ) . Jump up ^ Tomkins , Calvin , `` The Man Who Walks on Air , '' New Yorker Magazine ,
1999 , excerpted in Life Story , by David Remnick , Modern Library Paperback edition , 2001 . Jump up ^ `` Sneaky Juggler Has Ball Up In Sky At Notre Dame '' .
The Ogden - Standard Examiner ( AP story ) . June 27 , 1971 . p. 1 . Jump up ^ `` WGBH American Experience . New York : The Center of the World - PBS '' . Jump
up ^ Man On Wire DVD , `` Philippe Petit 's Sydney Harbor Bridge Crossing '' bonus feature .
</item 15>

<item 16>
Philippe Petit
He performed for 45 minutes , making eight passes along the wire . The following week , he celebrated his 25th birthday . All charges were dismissed in exchange
for him doing a performance in Central Park for children . Since then , Petit has lived in New York , where he has been artist - in - residence at the Cathedral
of St. John the Divine , also a location of other aerial performances . He has done wire walking as part of official celebrations in New York , across the
United States , and in France and other countries , as well as teaching workshops on the art . In 2008 , Man on Wire , a documentary directed by James Marsh
about Petit 's walk between the towers , won numerous awards . He was also the subject of a children 's book and an animated adaptation of it , released in 2005
. The Walk , a movie based on Petit 's walk , was released in September 2015 , starring Joseph Gordon - Levitt as Petit and directed by Robert Zemeckis . He
also became adept at equestrianism , juggling , fencing , carpentry , rock - climbing , and bullfighting .
</item 16>

<item 17>
Philippe Petit
In planning for the Twin Towers walk , Petit had to learn how to accommodate such issues as the swaying of the high towers due to wind , which was part of their
design ; effects of wind and weather on the wire at that height , how to rig a 200 ft ( 61 m ) steel cable across the 138 ft ( 42 m ) gap between the towers (
at a height of 1,368 ft ( 417 m ) ) , and how to gain entry with his collaborators , first to scope out the conditions and lastly , to stage the project . They
had to get heavy equipment to the rooftops . He traveled to New York on numerous occasions to make first - hand observations . Since the towers were still under
construction , Petit and one of his collaborators , New York - based photographer Jim Moore , rented a helicopter to take aerial photographs of the buildings .
Jean - François and Jean - Louis helped him practice in a field in France , and accompanied him to take part in the final rigging of the project , as well as to
photograph it . Francis Brunn , a German juggler , provided financial support for the proposed project and its planning .
</item 17>

<item 18>
Philippe Petit
I learned the backward somersault , the front somersault , the unicycle , the bicycle , the chair on the wire , jumping through hoops . But I thought , `` What
is the big deal here ? It looks almost ugly . '' So I started to discard those tricks and to reinvent my art . In June 1971 , Petit secretly installed a cable
between the two towers of Notre Dame de Paris . On the morning of June 26 , 1971 , he `` juggled balls '' and `` pranced back and forth '' as the crowd below
applauded . World Trade Center walk ( edit ) Before his Twin Towers walk , Petit was known to New Yorkers for his frequent tightrope - walking performances and
magic shows in the parks of New York , especially Washington Square Park . Petit 's most famous performance was in August 1974 , conducted on a wire between the
roofs of the Twin Towers of the World Trade Center in Manhattan , a quarter mile above the ground . He performed for 45 minutes , making eight passes along the
wire , during which he walked , danced , lay down on the wire , and saluted watchers from a kneeling position .
</item 18>

<item 19>
Philippe Petit
CBS . Colbert , Stephen ( 27 January 2009 ) . `` Philippe Petit '' . Comedy Central . Langston , Bonnie ( 24 April 2009 ) . `` Still Working the Wire '' . Daily
Freeman . Tucker , Reed ( 13 April 2008 ) . `` The Man Who Walked Between the Twin Towers Stars in a New Documentary on his High - Wire Act '' . New York Post .
Heller , Sabine ( 10 May 2010 ) . `` Philippe Petit , Man On Wire : `` I 'm Afraid of Animals With Too Many Legs or No Legs at All '' `` . Huffington Post .
Grace , Lichtenstein ( 8 August 1974 ) . `` Stuntman , Eluding Guards , Walks a Tightrope Between Trade Center Towers '' . New York Times . `` Not My Job :
Philippe Petit '' . NPR. 7 February 2009 . External links ( edit ) Columbia Artists Management Inc . -- Philippe Petit Wikimedia Commons has media related to
Philippe Petit . MSA - The Man Who Walked Between The Towers .
</item 19>

<item 20>
Philippe Petit
Jump up ^ Higginbotham , Adam ( 19 January 2003 ) . `` The second part of Philippe Petit 's story '' . The Guardian . London . Jump up ^ Lichtenstein , Grace (
8 August 1974 ) . `` Stuntman , Eluding Guards , Walks a Tightrope Between Trade Center Towers '' . The New York Times . Retrieved 31 October 2010 . ^ Jump up
to : `` Before & After ; Talking of the Towers '' The New York Times . Jump up ^ Kilgannon , Corey ( 7 August 2005 ) . `` Tightrope Walk Between Twin Towers Is
Recalled '' . The New York Times . Jump up ^ kingkongphoto123 ( 2009 - 02 - 22 ) . `` My hero Phillipe Petit wins Oscar '' . YouTube . Retrieved 2012 - 06 - 27
. Jump up ^ Adam Higginbotham , `` Touching the Void '' , The Observer , 19 January 2003 Jump up ^ `` The House That Came Wired '' .
</item 20>
=== END ITEM id=fe6a257b197aaf02 ===
