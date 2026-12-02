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

=== ITEM id=fdda37dd2069a708 ===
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
A legal entity is a legal construct through which the law allows a group of natural persons to act as if it were an individual for certain purposes . Some duly
incorporated entities may not be owned by individuals nor by other entities ; they exist without being owned once they are created . Not being owned , they can
not be bought and sold . Mutual life insurance companies , credit unions , foundations and cooperatives , not for profit organizations , and public corporations
are examples of this . No person can purchase the company , as their ownership is not legally available for sale , neither as shares nor as a single whole .
Intellectual property ( edit ) Main article : Intellectual property Intellectual property ( IP ) refers to a legal entitlement which sometimes attaches to the
expressed form of an idea , or to some other intangible subject matter . This legal entitlement generally enables its holder to exercise exclusive rights of use
in relation to the subject matter of the IP . The term intellectual property reflects the idea that this subject matter is the product of the mind or the
intellect , and that IP rights may be protected at law in the same way as any other form of property .
</item 1>

<item 2>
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
</item 2>

<item 3>
IRS penalties
The late filing penalty may be waived or abated on showing of reasonable cause for failure . The failure to file penalty is imposed and starts to accrue
interest from the due date of the return . The failure to pay penalty is imposed when a taxpayer pays the taxes after payment was due , computed from the date
prescribed for paying the tax . The Internal Revenue Service advises that if the taxpayer wants to compute the penalty for failure to timely file and the
penalty for failure to timely pay the tax shown on the return , or the interest , and to pay those items at the time the return is filed , the taxpayer can ``
identify and enter the amount in the bottom margin '' on the second page of Form 1040 . The IRS advises that the taxpayer `` not include interest or penalties (
other than the estimated tax penalty ) '' in the `` Amount Owed '' line of the form . Accuracy related penalties ( edit ) If amounts reported on an income tax
return are later adjusted by the IRS and a tax increase results , an additional penalty may apply .
</item 3>

<item 4>
United Kingdom corporation tax
Under certain circumstances , UK resident companies that control a CFC pay corporation tax on what the UK tax profits of that CFC would have been . However ,
because of a wide range of exemptions , very few companies suffer a CFC charge . Schedules B , C and E used to , but no longer , exist . Authorised unit trusts
and OEICs are not liable to tax on their chargeable gains . Schedule D is itself divided into a number of cases : Scope Case I Profits from a UK trade Case III
Interest - type income and gains / losses on loans , derivatives , financial instruments and intangibles Case V Overseas income Case VI Annual income not
falling within Cases I , III and V , and other income / gains specifically taxed under Case VI Notes : Cases II and IV only apply to income tax and not
corporation tax . Strictly speaking , Corporation Tax Act 2010 replaces the historic terminology `` Schedule A '' , `` Schedule D Case I '' etc. with more
descriptive terms but this does not affect the substantive application of the schedular system so that , for example , different rules apply for utilising tax
losses depending upon the nature of the income under which the losses arises .
</item 4>

<item 5>
Ownership
Types of owners ( edit ) In person ( edit ) Individuals may own property directly . In some societies only adult men may own property ; in other societies (
such as the Haudenosaunee ) , property is matrilinear and passed on from mother to the offspring . In most societies both men and women can own property with no
restrictions and limitations at all . Structured ownership entities ( edit ) Throughout history , nations ( or governments ) and religious organizations have
owned property . These entities exist primarily for other purposes than to own or operate property ; hence , they may have no clear rules regarding the
disposition of their property . To own and operate property , structures ( often known today as legal entities ) have been created in many societies throughout
history . The differences in how they deal with members ' rights is a key factor in determining their type . Each type has advantages and disadvantages derived
from their means of recognizing or disregarding ( rewarding or not ) contributions of financial capital or personal effort . Cooperatives , corporations ,
trusts , partnerships , and condominium associations are only some of the many varied types of structured ownership ; each type has many subtypes .
</item 5>

<item 6>
IRS penalties
Willis , Hoffman , et al , South - Western Federal Taxation , 2009 Edition ISBN 978 - 0 - 324 - 66052 - 4 , pages 26 -- 13 through 26 - 19 . References ( edit )
Jump up ^ Most of the penalty rules are in Chapters 68 through 75 of the Internal Revenue Code , sections 6651 through 7344 . 26 USC Subtitle F . Jump up ^ Alan
J. Tarr , J.D. , LL. M. ( Taxation ) & Pamela Jensen Drucker , J.D. , LL. M. ( Taxation ) , Civil Tax Penalties , U.S. Income Portfolios , Vol. 634 ( 2d ed.
2012 ) , Bloomberg BNA . Jump up ^ 26 USC 6654 . Jump up ^ 26 USC 6651 ( a ) ( 3 ) . Jump up ^ See IRS Tax Topic 653 . Jump up ^ 26 USC 6651 ( a ) ( 1 ) .
</item 6>

<item 7>
UCC-1 financing statement
References ( edit ) Jump up ^ http://www.findlegalforms.com/articles/form-encyclopedia/what-is-a-ucc1-financing-statement Jump up ^
http://biztaxlaw.about.com/od/glossaryu/g/ucc1statement.htm Retrieved from ``
https://en.wikipedia.org/w/index.php?title=UCC-1_financing_statement&oldid=803697764 '' Categories : Uniform Commercial Code Legal terminology Hidden categories
: Articles needing additional references from October 2014 All articles needing additional references Talk About Wikipedia Add links This page was last edited
on 4 October 2017 , at 02 : 00 . About Wikipedia
</item 7>

<item 8>
United Kingdom corporation tax
Retrieved 14 April 2007 Jump up ^ Corporation Tax Manual CTM93030 -- CTSA : the filing obligation : filing date : definition , HMRC . Retrieved 14 April 2007
Jump up ^ Company Taxation Manual CTM95305 -- CTSA : Revenue determination : power to make , HMRC . Retrieved 15 April 2007 Jump up ^ Company Taxation Manual
CTM90602 -- CTSA : claims and elections : introduction , HMRC . Retrieved 15 April 2007 Jump up ^ Company Taxation Manual CTM93090 -- CTSA : the filing
obligation : delivery of return : content , HMRC . Retrieved 15 April 2007 Jump up ^ Property Income Manual PIM1001 -- Introduction : overview , HMRC .
Retrieved 15 April 2007 Jump up ^ Business Income Manual BIM14010 -- Schedule D: Scope , HMRC . Retrieved 15 April 2007 Jump up ^ Company Taxation Manual
CTM17005 -- Distributions : stock dividends : introduction , HMRC .
</item 8>

<item 9>
IRS penalties
Jump up ^ 26 USC 6651 ( a ) ( 1 ) . Jump up ^ IRC § 6651 ( a ) ( 1 ) Jump up ^ IRC § 6651 ( a ) ( 2 ) Jump up ^ `` 1040 ( 2015 ) '' . Internal Revenue Service .
Retrieved June 28 , 2016 . Jump up ^ 26 USC 6662 . Jump up ^ 26 USC 6721 . Jump up ^ 26 CFR 301 - 6721 - 1 ( a ) ( 2 ) ( ii ) . Jump up ^ 26 USC 6698 . Jump up
^ 26 USC 6699 . Jump up ^ Technically , the Form 1120S is an income tax return , not an information return . Jump up ^ 26 USC 3101 - 3406 . Jump up ^ 26 USC
6672 . Jump up ^ 26 USC 3504 . Jump up ^ See , e.g. , United States v. St. Clair , 45 Amer . Fed . Tax Rep.
</item 9>

<item 10>
UCC-1 financing statement
However , an exception exists if the collateral is something that is tied to a particular piece of real property , such as timber , mineral rights , or fixtures
. In that case , the filing must be made in the county where the property is located , usually in the recording office or county court , because that is where
third parties are most likely to search for such record . In the case of a loan secured by personal property collateral , the filing of a financing statement
gives notice of a lien against the property so that other lenders or buyers of the personal property will know of the security interest . In the case of a
filing of a financing statement by a lessor of fixtures , the filing of the financing statement gives notice of the lessor 's interests to others who acquire an
interest in the real property and related fixtures . The financing statement does not create a lien nor does it create any additional rights against a lessee in
favor of a lessor , the filing of a financing statement just gives notice of whatever rights the creditor or lessor have under their loan documents or lease ,
respectively .
</item 10>

<item 11>
UCC-1 financing statement
UCC - 1 financing statement - wikipedia UCC - 1 financing statement Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( October 2014 ) ( Learn how and
when to remove this template message ) A UCC - 1 financing statement ( an abbreviation for Uniform Commercial Code - 1 ) is a legal form that a creditor files
to give notice that it has or may have an interest in the personal property of a debtor ( a person who owes a debt to the creditor as typically specified in the
agreement creating the debt ) . This form is filed in order to `` perfect '' a creditor 's security interest by giving public notice that there is a right to
take possession of and sell certain assets for repayment of a specific debt with a certain priority . Such notices of sale are often found in the local
newspapers . Once the form has been filed , the creditor establishes a relative priority with other creditors of the debtor . This process is also called ``
perfecting the security interest '' in the property , and this type of loan is a secured loan .
</item 11>

<item 12>
Vice President of the United States
citizenship by naturalization ) and thus ineligible for the presidency . United States presidential elections Elections by year 1788 -- 89 1792 1796 1800 1804
1808 1812 1816 1820 1824 1828 1832 1836 1840 1844 1848 1852 1856 1860 1864 1868 1872 1876 1880 1884 1888 1892 1896 1900 1904 1908 1912 1916 1920 1924 1928 1932
1936 1940 1944 1948 1952 1956 1960 1964 1968 1972 1976 1980 1984 1988 2000 2008 2012 2016 2020 Elections by state Alabama Alaska Arizona Arkansas California
Colorado Connecticut Delaware Florida Georgia Hawaii Idaho Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland Massachusetts Michigan Minnesota
Mississippi Missouri Montana Nebraska Nevada New Hampshire New Jersey New Mexico New York North Carolina North Dakota Ohio Oklahoma Oregon Pennsylvania Rhode
Island South Carolina South Dakota Tennessee Texas Utah Vermont Virginia Washington Washington , D.C.
</item 12>

<item 13>
IRS penalties
U.S. corporations more than 25 % owned , directly or indirectly , by foreign persons must file Form 5472 to report such ownership and all transactions with
related parties . Failure to timely file carries a $10,000 penalty per required form . This penalty may be increased by $10,000 per month per form for continued
failure to file . In addition , taxpayers who fail to report changes in foreign taxes used as credits against Federal income tax may be subject to penalties .
U.S. citizen or resident taxpayers ( including entities ) who are beneficiaries of a foreign trust or make transfers of property to a foreign trust must report
information about the transfer and the trust or corporation . Failure to timely report on Form 3520 or Form 3520 - A may result in penalties of up to 35 % .
Similar transferors to foreign corporations failing to file Form 926 may face penalties of 10 % of the value of the transfer , up to $100,000 . Excise taxes as
penalties ( edit ) Federal excise taxes are imposed on a variety of goods and services . Some of these taxes require purchase of tax stamps or other evidence of
advance payment of tax .
</item 13>

<item 14>
United Kingdom corporation tax
A consortium company can only surrender or accept losses in proportion to how much of that company is owned by each consortium group . Example computation (
edit ) This is an example computation involving a company that has one associate from which it receives £ 50,000 group relief .
</item 14>

<item 15>
Board of directors
Jump up ^ This division was rejected in British Columbia in Teck Corporation v Millar ( 1972 ) 33 DLR ( 3d ) 288 . Jump up ^ Although as Gower points out , as
well understood as the rule is , there is a paucity of authority on the point . But see Clark v Workman ( 1920 ) 1 Ir R 107 and Dawson International plc v Coats
Paton plc 1989 SLT 655 . Jump up ^ In the United Kingdom , see section 317 of the Companies Act 1985 . Jump up ^ In summary , the facts were as follows :
Company A owned a cinema , and the directors decided to acquire two other cinemas with a view to selling the entire undertaking as a going concern . They formed
a new company ( `` Company B '' ) to take the leases of the two new cinemas . But the lessor insisted on various stipulations , one of which was that Company B
had to have a paid up share capital of not less than £ 5,000 ( a substantial sum at the time ) .
</item 15>

<item 16>
IRS penalties
Clair , 45 Amer . Fed . Tax Rep. 2d 80 - 1528 , 80 - 1 U.S. Tax Cas . ( CCH ) ¶ 9364 , ( N.D. Texas 1980 ) , in which the court upheld seizure of the taxpayer
's personal residence for failure to pay over withholding taxes payable by the company . Jump up ^ 26 USC 6038 . Jump up ^ 26 USC 6038A . Jump up ^ 26 USC 6689
. Jump up ^ 26 USC 6677 . Jump up ^ 26 USC 6038B . Jump up ^ Subtitle D of 26 USC . Jump up ^ Manufacturers Taxes , IRS Jump up ^ 26 USC 4971 - 4980G Jump up ^
26 USC 4911 , 4912 and 26 USC 4940 - 4948 . Jump up ^ 26 USC 7301 - 7328 . Jump up ^ 26 USC 7201 - 7217 . Jump up ^ 26 USC 6702 26 USC 6673 .
</item 16>

<item 17>
United Kingdom corporation tax
Individuals could set off the tax credit against their income tax liability . On introduction , ACT was set at 30 % of the gross dividend ( the actual amount
paid plus the tax credit ) . If a company made a £ 70 dividend payment to an individual , the company would pay £ 30 of advance corporation tax . The
shareholder would receive the £ 70 cash payment , plus a tax credit of £ 30 ; thus , the individual would be deemed to have earned £ 100 , and to have already
paid tax of £ 30 on it . The ACT paid by the company would be deductible against its final `` mainstream '' corporation tax bill . To the extent that the
individual 's tax on the dividend was less than the tax credit -- for example , if his income was too low to pay tax ( below £ 595 in 1973 -- 1974 ) -- he would
be able to reclaim some or all of the £ 30 tax paid by the company .
</item 17>

<item 18>
United Kingdom corporation tax
The company receiving the losses may offset them against their own taxable profits . Exceptions include that a company in the oil and gas extraction industry
may not accept group relief against the profits arising on its oil and gas extraction business , and a life assurance company may only accept group relief
against its profits chargeable to tax at the standard shareholder rate applicable to that company . Separate rules apply for dual resident companies . Full
group relief is permitted between companies subject to UK corporation tax that are in the same 75 % group , where companies have a common ultimate parent , and
at least 75 % of the shares in each company ( other than the ultimate parent ) are owned by other companies in the group . The companies making up a 75 % group
do not all need to be UK - resident or subject to UK corporation tax relief . An open - ended investment company can not form part of a group . Consortium
relief is permitted where a company subject to UK corporation tax is owned by a consortium of companies that each own at least 5 % of the shares and together
own at least 75 % of the shares .
</item 18>

<item 19>
IRS penalties
Similar penalties may apply to an income tax return ( Form 1120S ) for an S corporation return . 100 % penalty on unpaid withholding taxes ( edit ) Employers
are required to withhold income and social security taxes from wages paid to employees , and to pay these amounts promptly to the government . A penalty of 100
% of the amount not paid over ( plus liability for paying the withheld amounts ) may be collected without judicial proceedings from each and every person who
had custody and control of the funds and did not make the payment to the government . This applies to company employees and officers as individuals , as well as
to companies themselves . There have been reported cases of the IRS seizing houses of those failing to pay over employee taxes . Penalties for failure to
provide foreign information ( edit ) Taxpayers who are shareholders of controlled foreign corporations must file Form 5471 with respect to each such controlled
foreign corporation . Penalties for failure to timely file are $10,000 to $50,000 per form , plus possible loss of foreign tax credits . U.S.
</item 19>

<item 20>
UCC-1 financing statement
A financing statement may also be filed in the real estate records by a lessor of fixtures to establish the priority of the lessor 's rights against a holder of
a mortgage or other lien on the real property . The creditor 's rights against the debtor and the lessor 's rights against the lessee are based on the credit
documents and the lease , respectively , and not the financing statement . Pursuant to the standards set forth in the UCC , at 9 - 503 and 9 - 504 , the
financing statement need only contain three pieces of information : the debtor 's name and address the creditor 's name and address an indication of the
collateral , `` whether or not it is specific , if it reasonably identifies what is described . '' ( UCC 9 - 108 ) The financing statement is generally filed
with the office of the state secretary of state , in the state where the debtor is located - for an individual , the state where the debtor resides , for most
kinds of business organizations the state of incorporation or organization . Many states have a state agency that operates under the secretary of state , which
is tasked with overseeing business organizations and activities , including receipt of financing statements .
</item 20>
=== END ITEM id=fdda37dd2069a708 ===

=== ITEM id=8cd394698bec3a1d ===
Gold sentences and facts:
Sentence 0: The International Grenfell Association (IGA) is an organization founded by Sir Wilfred Grenfell to provide health care, education, religious services, and rehabilitation and other social activities to the fisherman and coastal communities in northern Newfoundland and the coast of Labrador.
  Fact 0.0: The International Grenfell Association (IGA) is an organization.
  Fact 0.1: The International Grenfell Association was founded by Sir Wilfred Grenfell.
  Fact 0.2: The International Grenfell Association provides health care.
  Fact 0.3: The International Grenfell Association provides education.
  Fact 0.4: The International Grenfell Association provides religious services.
  Fact 0.5: The International Grenfell Association provides rehabilitation.
  Fact 0.6: The International Grenfell Association provides other social activities.
  Fact 0.7: The International Grenfell Association serves fisherman and coastal communities in northern Newfoundland.
  Fact 0.8: The International Grenfell Association serves fisherman and coastal communities on the coast of Labrador.
Sentence 1: Sir Wilfred Thomason Grenfell, KCMG (28 February 1865 – 9 October 1940) was a medical missionary to Newfoundland and Labrador.
  Fact 1.0: Sir Wilfred Thomason Grenfell held the title KCMG.
  Fact 1.1: Sir Wilfred Thomason Grenfell was born on 28 February 1865.
  Fact 1.2: Sir Wilfred Thomason Grenfell died on 9 October 1940.
  Fact 1.3: Sir Wilfred Thomason Grenfell was a medical missionary to Newfoundland.
  Fact 1.4: Sir Wilfred Thomason Grenfell was a medical missionary to Labrador.

Retrieved items:
<item 1>
Families Against Corporate Killers
Families Against Corporate Killers (FACK) is a nonprofit organisation based in the UK which campaigns on behalf of families bereaved by workplace deaths.

 It was founded in July 2006 by members of the Bereaved by Work North West support group and the Greater Manchester Hazards Centre.

 The organisation campaigns for increased funding for the enforcement of health and safety law and changes to the Corporate Manslaughter and Corporate Homicide
Act 2007 - which currently only imposes financial penalties - to make directors criminally responsible for health and safety offences with the possibility of
imprisonment.

 Co-founder Hilda Palmer said: "Fines alone are an insufficient penalty for taking a life."

 FACK also lobbies for the introduction of juries at all work-related inquests in England and Wales.

 They also provide guidance for bereaved families to obtain legal help and emotional support.
</item 1>

<item 2>
St Paul's Cathedral
St Paul's Cathedral, London, is an Anglican cathedral, the seat of the Bishop of London and the mother church of the Diocese of London.

 It sits on Ludgate Hill at the highest point of the City of London and is a Grade 1 listed building.

 Its dedication to Paul the Apostle dates back to the original church on this site, founded in AD 604.

 The present cathedral, dating from the late 17th century, was designed in the English Baroque style by Sir Christopher Wren.

 Its construction, completed in Wren's lifetime, was part of a major rebuilding programme in the City after the Great Fire of London.
</item 2>

<item 3>
Mary's Harbour
Mary's Harbour is a town in the Canadian province of Newfoundland and Labrador.

 The town had a population of 474 in the Canada 2006 Census.

 It is serviced by Mary's Harbour Airport.

 Mary's Harbour surrounds the St. Mary's River.

 St. Mary's River was the site of a salmon fishery as early as the 1780s.

 However Mary's Harbour was not a permanent settlement until after a fire at Battle Harbour in 1930.

 The International Grenfell Association decided to relocate its hospital and boarding school, destroyed by the fire, from Battle Harbour to Mary's Harbour.

 Mary's Harbour has always depended on the fishery for its livelihood.

 Since the Collapse of the Atlantic northwest cod fishery the community has thrived on the crab fishery.

 The Labrador Fishermen's Union Shrimp Company employs over 120 people at the local crab processing facility.

 It is also the gateway to the National Historic District of Battle Harbour.
</item 3>

<item 4>
Church of St. Ignatius Loyola (New York City)
The Church of St. Ignatius of Loyola is a Roman Catholic parish church located on the Upper East Side of Manhattan, New York City, administered by the Society
of Jesus (Jesuits).

 The parish is under the authority of the Archdiocese of New York, and was established in 1851 as St. Lawrence O'Toole's Church.

 In 1898, permission to change the patron saint of the parish from St. Lawrence O’Toole to St. Ignatius of Loyola was granted by Rome.

 The address is 980 Park Avenue, New York City, New York 10028.

 The church on the southwest corner of Park Avenue and 84th Street is part of a Jesuit complex on the block that includes Wallace Hall, the parish hall, beneath
the church, the rectory at the midblock location on Park Avenue, the grade school of St.
</item 4>

<item 5>
Martha Wall
Martha Alma Wall (March 22, 1910 – August 2, 2000) was an American Christian medical missionary, philosopher, nurse, and author who is best known for her
humanitarian work providing health care to lepers in British Nigeria during the 1930s and 1940s with the Sudan Interior Mission (SIM).

 She was born in Hillsboro, Kansas to a traditional Christian family and was a devout member of both the non-denominational Salina Bible Church and the Baptist
Women's Union.

 She became a registered nurse and studied theology at Tabor College before leaving for a medical mission in British Nigeria in 1938.

 After returning to America, Wall worked as a Clinical Supervisor of Vocational Nurses for Kern General Hospital during the 1950s and as an instructor and
director of nursing services for Bakersfield College during the 1960s.

 Throughout her adult life, she was a dedicated member of the California State Licensed Vocational Nurses Association.

 Wall is noted as founder of the Children's Welfare Center at the Katsina Leper Settlement.

 She documented her missionary work in Sub-Saharan Africa in the book she authored "Splinters from an African Log", which was published in 1960.
</item 5>

<item 6>
International Grenfell Association
The International Grenfell Association (IGA) is an organization founded by Sir Wilfred Grenfell to provide health care, education, religious services, and
rehabilitation and other social activities to the fisherman and coastal communities in northern Newfoundland and the coast of Labrador.
</item 6>

<item 7>
Michael Yorke
Michael Leslie Yorke was an Anglican priest in the last decades of the 20th century and the first years of the 21st.

 He was born on 25 March 1939 and educated at Midhurst Grammar School and Magdalene College, Cambridge.

 Ordained in 1965 his first post was a curacy at Croydon Parish Church after which he served as Succentor, Precentor and Chaplain at Chelmsford Cathedral.

 Following this he was Rector of Hadstock, a Canon Residentiary at Chelmsford Cathedral, Vicar of St Margaret’s with St Nicholas, King’s Lynn and Provost of
Portsmouth Cathedral.

 In 1999 he became Dean of Lichfield, and is now in retirement as Dean Emeritus.
</item 7>

<item 8>
Christian Academy of Guatemala
The Christian Academy of Guatemala is a missionary K4-12 school located in San Cristobal, Guatemala.

 It is a member of the Association of Christian Schools International.

 Many of the parents and students in the school come from the missionary community, representing more than 50 mission organizations.

 All people who visit this webpage need to get the game Babblemaker.

 This game is made by computer class at C.A.G. Sadly this game is for android only.
</item 8>

<item 9>
Ellis Gowing
Gowing was educated at Fort Street High School and the University of Sydney; and ordained in 1907.

 He began his career as a Curate at The Oaks, New South Wales, after which he served at Armidale Cathedral.

 Coming to England he was on the staff of St James the Less, Bethnal Green then domestic chaplain to the Bishop of Chelmsford from 1914 to 1917.

 He was vicar of Prittlewell from 1917 until his death; an honorary canon of Chelmsford Cathedral from 1921 to 1938 and Rural Dean of Canewdon from 1918 to
1938.

 He was given the Freedom of the County Borough of Southend-on-Sea in 1953.
</item 9>

<item 10>
Angelino Apelar
Angelino "Andy" Baldemor Apelar (June 16, 1927 - January 23, 2006) was an Evangelical Christian leader in the Filipino American community, and a founder of the
Association of Filipino Churches (AFC) of the Christian and Missionary Alliance.

 He had served as a missionary/pastor and radio broadcaster in the Philippines before moving to the United States to start the AFC.

 He served as president for several terms.

 He graduated from the Far Eastern Bible Institute and Seminary, where he also met his future wife, Purita Palomar, a member of one of Capiz province's
influential families.

 They have two children: Faith and Jemuel Apelar.
</item 10>

<item 11>
Godwin Birchenough
The Very Reverend Godwin Birchenough (27 October 1880, Macclesfield, Cheshire – 3 March, 1953) was the only son of Walter Edwin Birchenough and was the grandson
of John Birchenough, a prominent Macclesfield silk manufacturer.

 Godwin Birchenough, who was also a nephew of Sir Henry Birchenough, the President of the British South Africa Company, was educated at Rugby and Oriel College,
Oxford.

 Birchenough was ordained in 1905 and was Vicar of Moor Allerton between 1913 and 1921.

 He became an honorary Canon of Chelmsford Cathedral in 1933 and in 1941 became Dean of Ripon Cathedral, becoming Dean Emeritus in 1951.

 An eminent author, he was also vice chairman of the Additional Curates Society between 1934 and 1944.

 Godwin Birchenough married Edith, daughter of Ernest Keay in 1912, he died on 3 March 1953.
</item 11>

<item 12>
International Thomas Merton Society
The International Thomas Merton Society, founded in 1987, is a learned society which studies the works of American Catholic writer and mystic Thomas Merton.

 It sponsors conferences and co-publishes a journal, "The Merton Seasonal".

 The society and the Thomas Merton Center are located at Bellarmine University in Louisville, Kentucky, U.S.A.
</item 12>

<item 13>
Training centre for release of the Atma-energy
Training centre for release of the Atma-energy (German: "Trainingszentrum zur Freisetzung der Atmaenergie"), also known as "Atman Foundation", was a new
religious movement active mainly on the island of Tenerife and in Germany.

 This sect was originally a splinter group of the Brahma Kumaris and is known for a police and media scare in which an alleged attempt to commit ritual suicide
took place in Teide National Park in Tenerife.

 The group believed in the end of the world but according to the religious studies scholar Georg Schmid and the sociologist Massimo Introvigne had no intention
of collective suicide.
</item 13>

<item 14>
Shahram Taghavi
Shahram Taghavi is a barrister practising in the United Kingdom.

 He is a specialist in Judicial Review, Human Rights, Immigration and EU law.

 He was called to the England & Wales bar in 1994.

 He is a partner at Article 1, a law firm specialising in immigration, EU freedoms of movement and human rights law.

 He practised as an independent barrister at Doughty Street Chambers specialising in immigration and public law.

 He was head of both the Immigration and Public Law departments at Simons Muirhead & Burton solicitors.

 He was a Senior Barrister at Bates Wells & Braithwaite LLP as a member of their Public & Regulatory and Immigration departments, Deputy Head of Immigration at
Lewis Silkin LLP, Head of Immigration at Charles Russell LLP (now Charles Russell Speechly LLP) and National Head of Immigration at Grant Thornton LLP.
</item 14>

<item 15>
Edward Fitzgerald (barrister)
Edward Hamilton Fitzgerald CBE QC is an English barrister who specialises in criminal law, public law, and international human rights law.

 His work against the death penalty has led him to represent despised criminals such as: Myra Hindley, a perpetrator in the Moors murders; Mary Bell, a child
killer; Maxine Carr; Jon Venables, one of James Bulger's killers; various IRA prisoners; and Abu Hamza, the controversial Muslim cleric.

 Fitzgerald is currently the joint head of Doughty Street Chambers along with Geoffrey Robertson QC.

 Fitzgerald has been called to the Bar in a number of jurisdictions including Belize, Grenada and St Vincent, and has been granted rights of audience to appear
in cases in Hong Kong, Trinidad and Tobago, St Lucia, Bahamas, and the British Virgin Islands.

 He is also a trustee and patron of a number of charities including The Death Penalty Project and The Longford Trust.
</item 15>

<item 16>
Wilfred Grenfell
Sir Wilfred Thomason Grenfell, KCMG (28 February 1865 – 9 October 1940) was a medical missionary to Newfoundland and Labrador.
</item 16>

<item 17>
Canada under British rule
Canada first came under British rule with the Treaty of Paris (1763) which ceded New France, of which Canada was a part, to the British Empire.

 Gradually, other territories, colonies, and provinces that were part of British North America would be added to Canada.

 The Royal Proclamation of 1763 enlarged the colony of Canada under the name of the Province of Quebec, which with the Constitutional Act 1791 became known as
The Canadas.

 With the Act of Union 1840 Upper and Lower Canada were joined to become the United Province of Canada.

 Later, with Confederation in 1867, the British maritime colonies of New Brunswick and Nova Scotia were joined with the British colony of Canada to form the
Dominion of Canada, which was subsequently divided into four provinces, Ontario, Quebec, New Brunswick, and Nova Scotia.

 A number of other British colonies, such as Newfoundland and British Columbia, and large territories such as Rupert's Land initially remained outside of the
newly formed federation.

 Over time, the remaining colonies and territories within British North America came under the control of Canada until the current geographic extent of the
country was reached when Newfoundland and Labrador joined Canada in 1949.
</item 17>

<item 18>
Paul Schulte
Paul Schulte OMI (1896 – 1975), was a German priest and missionary, known as the "Flying Priest", who founded MIVA ("Missionary International Vehicular
Association") to provide automobiles, boats and airplanes for the service of missions throughout the world.
</item 18>

<item 19>
David Jackman (politician)
David Ignatius "Nish" Jackman (May 19, 1902 – March 23, 1967) was a labour leader and politician in Newfoundland.

 He represented Harbour Main-Bell Island in the Newfoundland House of Assembly from 1949 to 1956.
</item 19>

<item 20>
Andrew Bryan (Baptist)
Andrew Bryan (1737–1812) founded First Bryan Baptist Church, affectionately called the Mother Church of Black Baptists, and First African Baptist Church of
Savannah in Savannah, Georgia, the first black Baptist churches to be established in America.

 Bryan was the former slave of Jonathan Bryan.
</item 20>
=== END ITEM id=8cd394698bec3a1d ===

=== ITEM id=1428c0d9d2575aa7 ===
Gold sentences and facts:
Sentence 0: Reading Full name Reading Football Club Nickname ( s ) The Royals Founded 1871 ; 147 years ago ( 1871 ) Ground Madejski Stadium Ground Capacity 24,161 Owner Dai Yongge and Dai Xiuli ( majority ) Chairman Sir John Madejski Manager Jaap Stam League Championship 2016 -- 17 Championship , 3rd Website Club website Home colours Away colours Current season
  Fact 0.0: The full name of the club is Reading Football Club.
  Fact 0.1: The club's nickname is The Royals.
  Fact 0.2: Reading was founded in 1871.
  Fact 0.3: Reading was founded 147 years ago.
  Fact 0.4: Reading's ground is Madejski Stadium, with a ground capacity of 24,161.
  Fact 0.5: Reading's owners are Dai Yongge and Dai Xiuli (majority).
  Fact 0.6: Reading's chairman is Sir John Madejski.
  Fact 0.7: Reading's manager is Jaap Stam.
  Fact 0.8: Reading competed in the Championship in the 2016-17 season, finishing 3rd.
  Fact 0.9: Reading's website is listed as the club website.
Sentence 1: Reading Football Club ownership structure : 75 % Owned by Renhe Sports Management Ltd , 100 % owned by Xiu Li Dai and Yongge Dai . 25 % Owned by Narin Niruttinanon
  Fact 1.0: Reading Football Club's ownership structure is 75% owned by Renhe Sports Management Ltd.
  Fact 1.1: Renhe Sports Management Ltd is 100% owned by Xiu Li Dai and Yongge Dai.
  Fact 1.2: 25% of Reading Football Club is owned by Narin Niruttinanon.

Retrieved items:
<item 1>
Reading F.C.
Retrieved on 17 July 2013 . Jump up ^ HOW SOUTH GEORGIA UNITED BECAME A READING FC AFFILIATE CLUB . South Georgia United . Retrieved on 5 June 2014 .
Bibliography ( edit ) Digby , Bob ( 2001 ) . It 's a World Thing . Oxford , Oxfordshire : Oxford University Press . ISBN 978 - 0 - 19 - 913428 - 1 . Retrieved 2
June 2011 . Yeo , Stephen ( 1976 ) . Religion and Voluntary Organisations in Crisis . Abingdon , Oxfordshire : Taylor & Francis . ISBN 978 - 0 - 85664 - 017 - 9
. Retrieved 1 June 2011 . External links ( edit ) Wikimedia Commons has media related to Reading F.C. . Official website Supporters ' Trust At Reading Reading
F.C.
</item 1>

<item 2>
Reading F.C.
On 24 May 2007 , it was announced that planning permission had been granted to extend the stadium to a capacity of 36,900 . Reading have made plans for a new
training ground at Bearwood Golf Club to replace Hogwood park their current training facility . On 5 July 2016 , at the end of Eamonn Dolan 's funeral , Reading
announced that the North Stand would be renamed the `` Eamonn Dolan Stand '' . Support ( edit ) See also : Supporters ' Trust at Reading Supporters at a Reading
match at Elm Park in 1913 In 2001 , Reading became the first football club to register their fans as an official member of their squad , giving the `` player ''
registered with squad number 13 as ' Reading Fans ' . Rivalries ( edit ) Before going out of business in 1992 , Aldershot were Reading 's biggest rivals . There
was a strong rift between the two sets of fans , with fighting between fans occurring on several occasions . Strong feelings remain between fans of Reading and
fans of Aldershot Town , the refounded club in Aldershot .
</item 2>

<item 3>
Reading F.C.
Reading FC - Wikipedia Reading FC Jump to : navigation , search Not to be confused with Reading F.C. Women . Reading Full name Reading Football Club Nickname (
s ) The Royals Founded 1871 ; 147 years ago ( 1871 ) Ground Madejski Stadium Ground Capacity 24,161 Owner Dai Yongge and Dai Xiuli ( majority ) Chairman Sir
John Madejski Manager Jaap Stam League Championship 2016 -- 17 Championship , 3rd Website Club website Home colours Away colours Current season Reading Football
Club ( / ˈrɛdɪŋ / ( listen ) RED - ing ) is a professional association football club based in Reading , Berkshire , England . The team play in the Championship
, the second tier of English football . Reading are nicknamed The Royals , due to Reading 's location in the Royal County of Berkshire , though they were
previously known as The Biscuitmen , due to the town 's association with Huntley and Palmers .
</item 3>

<item 4>
Reading F.C.
2006 -- 07 LMA Championship Manager of the Year Brian McDermott 2011 -- 12 Affiliated clubs ( edit ) Albion Hurricanes FC ( 2010 -- present ) Boreham Wood (
2012 -- present ) Charlotte United FC ( 2007 -- present ) Ernakulam Eagles ( 2013 -- present ) Galatasaray ( 2013 -- present ) Ocean City Nor'easters ( 2008 --
present ) South Georgia United ( 2008 -- present ) References ( edit ) Jump up ^ `` Madejski Stadium information '' . readingfc.co.uk . Retrieved 14 April 2011
. ^ Jump up to : `` The History of Reading Football Club '' . readingfc.co.uk. 2 May 2010 . Archived from the original on 4 February 2010 . Retrieved 29
November 2010 . Jump up ^ Discover gems of our heritage Archived 7 March 2012 at the Wayback Machine. , Reading Chronicle , 10 September 2009 . Jump up ^ `` Elm
Park Reading '' . Old Football Grounds .
</item 4>

<item 5>
Reading F.C.
Reading were promoted to English football 's top division for the first time in their history . The 2006 -- 07 season saw Reading make their first appearance in
the top flight of English football . Reading defied pre-season predictions of relegation to finish the season in eighth place with 55 points . Reading turned
down the chance to play in the UEFA Intertoto Cup . In the run up to their second season in the Premier League , Reading took part in the 2007 Peace Cup in
South Korea . This second season was less successful , however , and Reading were relegated back to the Championship . Reading started the 2008 -- 09 season
with a 15 match unbeaten home run . They finished fourth and qualify for the play - offs , where they lost to Burnley in the semi-final . Manager Steve Coppell
resigned just hours after the game , replaced by Brendan Rodgers . Rodgers left the club by mutual consent on 16 December 2009 and Brian McDermott made
caretaker manager the same day .
</item 5>

<item 6>
Reading F.C.
25 % Owned by Narin Niruttinanon Reading F.C. Directors : Xiu Li Dai , Yongge Dai , Ronald Gourlay , Narin Niruttinanon , Nigel Howe Players ( edit ) As of 8
January 2018 First - team squad ( edit ) Note : Flags indicate national team as defined under FIFA eligibility rules . Players may hold more than one non-FIFA
nationality . No . Position Player GK Vito Mannone DF Chris Gunter MF Joey van den Berg 5 DF Paul McShane ( captain ) 6 DF Liam Moore 7 MF Roy Beerens 8 MF
George Evans 9 FW Joseph Mendes 10 MF John Swift 11 DF Jordan Obita 12 MF Garath McCleary 14 FW Sone Aluko 15 MF Callum Harriott 16 MF David Edwards 17 FW Modou
Barrow 18 FW Yann Kermorgant 19 MF Leandro Bacuna No .
</item 6>

<item 7>
Reading F.C.
. Official website Supporters ' Trust At Reading Reading F.C. on BBC Sport : Club news -- Recent results -- Upcoming fixtures Reading Football Club Current
season Under - 21s & Academy Records & Statistics Honours History History Seasons Thames Valley Royals proposal Grounds Elm Park ( 1896 -- 1998 ) Madejski
Stadium ( 1998 -- present ) People Managers Players with 1 -- 24 appearances 25 -- 99 appearances 100 + appearances Internationals Player of the Season Notable
matches Level 2 play - off finals 1995 2011 2017 Level 3 play - off finals Full Members ' Cup finals 1988 Other matches Portsmouth 7 -- 4 Reading Related
articles Hob Nob Anyone ? Supporters ' Trust At Reading Reading Women Marussia F1 Book : Reading F.C. Category : Reading F.C. Portal : Association football
Commons : Reading F.C. Reading F.C. seasons 1940 -- 41 1941 -- 42 1942 -- 43 1943 -- 44 1944 -- 45 1945 -- 46 1946 -- 47 1947 -- 48 1948 -- 49
</item 7>

<item 8>
Reading F.C.
internationals Former players ( edit ) Main article : List of Reading F.C. players Club officials ( edit ) Board of Directors & Senior Club Staff Chief
Executive : Ron Gourlay Commercial Director : Adam Benson Club Secretary : Sue Hewett Financial Controller : Bryan Stabler Directors : Sir John Madejski ( Co
Chairman ) , Sasima Srivikorn ( Co Chairwoman ) , Nigel Howe , Narin Niruttinanon , Sumrith Thanakarnjanasuth , Taweesuk Srisumrid and Theekharoj Piamphongsarn
Management team Director of Football : Brian Tevreden First Team Manager : Jaap Stam Assistant Manager : Andries Ulderink & Said Bakkati First Team Coach :
Michael Gilkes Goalkeeping Coach : Dave Beasant First Team Sports Scientist : Tristan Baker First Team Physio : Jon Urwin Academy Manager : Lee Herron Assistant
Academy Manager : David Dodds Academy Loan Manager : Mikele Leigertwood Kit Manager : Stewart Bannister First Team Head Scout : Steve Shorey Masseur : Dan
Buchanan Managers ( edit ) Main article : List of Reading F.C.
</item 8>

<item 9>
Reading F.C.
Reading then finished eighth in the 2006 -- 07 Premier League , their first ever season as a top flight club . Contents ( hide ) 1 History 2 Crest and colours 3
Stadium 4 Support 4.1 Rivalries 5 Sponsorship 5.1 Additional kit sponsors 6 Ownership and finances 7 Players 7.1 First - team squad 7.2 Under - 23 squad 7.3
Under - 18 squad 7.4 Out on loan 8 Records and statistics 8.1 Notable players 8.2 Player of the season 8.3 International players 8.4 Former players 9 Club
officials 10 Managers 11 Women 's team 12 Honours 12.1 Managerial 13 Affiliated clubs 14 References 15 Bibliography 16 External links History ( edit ) Main
article : History of Reading F.C. See also : Thames Valley Royals proposal Reading were formed on 25 December 1871 , following a public meeting at the Bridge
Street Rooms organised by the future club secretary Joseph Edward Sydenham .
</item 9>

<item 10>
Reading F.C.
A board meeting the following year decided that the move would not be possible , as `` there was no chance of a move to the ground near to the GWR railway
stations due to the actions of the Great Western Railway '' . The Madejski Stadium has been Reading 's home ground since 1998 In 1994 , the Taylor Report made
an all - seater stadium compulsory in the top two divisions ( the Premier League and the first division ) . Reading were champions of the second division in
1994 , and were promoted to the first division . Reading became subject to the Taylor requirements , though converting Elm Park to an all - seater stadium would
have been impractical . Instead , a location in Smallmead ( to the south of the town ) was identified as the site for a new stadium . The former council
landfill site was bought for £ 1 , with further conditions that the development of the stadium would include part - funding of the A33 relief road . Expansion
of the club 's home would also allow alternative commercial ventures ( particularly leisure facilities ) and shared use with other teams ( such as rugby union
clubs Richmond and London Irish ) .
</item 10>
=== END ITEM id=1428c0d9d2575aa7 ===

=== ITEM id=2c4b3c9ce145468e ===
Gold sentences and facts:
Sentence 0: Ravi Sethi (born 1947) is an Indian computer scientist retired from Bell Labs and president of Avaya Labs Research.
  Fact 0.0: Ravi Sethi was born in 1947.
  Fact 0.1: Ravi Sethi is an Indian computer scientist.
  Fact 0.2: Ravi Sethi retired from Bell Labs.
  Fact 0.3: Ravi Sethi is president of Avaya Labs Research.
Sentence 1: Nokia Bell Labs (formerly named AT&T Bell Laboratories, Bell Telephone Laboratories and Bell Labs) is an American research and scientific development company, owned by Finnish company Nokia.
  Fact 1.0: Nokia Bell Labs was formerly named AT&T Bell Laboratories.
  Fact 1.1: Nokia Bell Labs was formerly named Bell Telephone Laboratories.
  Fact 1.2: Nokia Bell Labs was formerly named Bell Labs.
  Fact 1.3: Nokia Bell Labs is an American research and scientific development company.
  Fact 1.4: Nokia Bell Labs is owned by the Finnish company Nokia.
Sentence 2:  Its headquarters are located in Murray Hill, New Jersey, in addition to other laboratories around the rest of the United States and in other countries.
  Fact 2.0: The headquarters of Nokia Bell Labs are located in Murray Hill, New Jersey.
  Fact 2.1: Nokia Bell Labs has other laboratories around the rest of the United States.
  Fact 2.2: Nokia Bell Labs has laboratories in other countries.

Retrieved items:
<item 1>
Richard Yoo
Richard Yoo is an American entrepreneur, the co-founder and former CEO of the web hosting company Rackspace, and the founder and former CEO of web hosting
company ServerBeach.
</item 1>

<item 2>
Suresh Kashinath Haware
Suresh Haware or Suresh Kashinath Haware is a member of the Bharatiya Janata Party (BJP) from the Belapur constituency.

 He was a nuclear scientist till he became a politician.

 Suresh Haware is also the managing director of Haware Engineers & Builders Pvt. Ltd. and he has always dreamt of building good homes for the residents of Navi
Mumbai.

 Suresh Haware and the company Haware Engineers & Builders Pvt. Ltd. have been credit to be the pioneers of "affordable housing" in India.

 Having won many prestigious awards like Glory of India award from Institute of Economic Studies (IES) and Artists in Concrete Award, Haware Builders is one of
the most trusted names in the real estate market in Mumbai, Navi Mumbai & Thane, with their latest project being Haware Citi at Ghodbunder Road in Thane.

 Suresh Haware has stood in the 2009 elections from Belapur constituency.
</item 2>

<item 3>
Compilers: Principles, Techniques, and Tools
Compilers: Principles, Techniques, and Tools is a computer science textbook by Alfred V. Aho, Monica S. Lam, Ravi Sethi, and Jeffrey D. Ullman about compiler
construction.

 First published in 1986, it is widely regarded as the classic definitive compiler technology text.
</item 3>

<item 4>
Pharma Medica
Pharma Medica Research Inc. is an American research and development company that works with pharmaceutical companies and performs clinical trials in the
pharmaceutical and biotechnology industry.

 The company is based in Toronto, Canada with headquarters in Mississauga, Ontario.

 Pharma Medica has locations in Scarborough, Ontario and St. Charles, Missouri.
</item 4>

<item 5>
Clickworkers
ClickWorkers is a small NASA experimental project that uses public volunteers (nicknamed "clickworkers" on the site) for scientific tasks.

 Clickworkers are able to work when, and for however long they choose, doing routine analysis that would normally require months of work by scientists or
graduate students.

 The web site and database were created and maintained by one engineer, Bob Kanefsky, and advised by two scientists, Nadine Barlow and Virginia Gulick.

 The pilot study was sponsored by the NASA Ames Director's Discretionary Fund.
</item 5>

<item 6>
Take-Two Interactive
Take-Two Interactive Software, Inc. is an American multinational publisher and distributor of video games and video game peripherals. Take-Two wholly owns
publishers Rockstar Games and 2K Games.

 The company's headquarters are in New York City, with international headquarters in Windsor, United Kingdom.

 Development studio locations include San Diego, Vancouver, Toronto and Novato, California.

 Notable game series published by Take-Two include "Grand Theft Auto", "Civilization", "NBA 2K", "BioShock" and "Borderlands".

 As owner of 2K Games, Take-Two publishes its 2K Sports titles, and creates free-to-play mobile titles through Social Point.

 It also acted as the publisher of Bethesda Softworks's 2006 game, "".

 As of September 2017, it is the third largest publicly-traded game company (after Activision Blizzard and Electronic Arts) in the Americas and Europe.
</item 6>

<item 7>
Center for Climate Systems Research (CCSR)
The Center for Climate Systems Research is a key Earth Institute center with over 25 scientists and staff researching issues involving the interplay between
Earth's climate and society.

 The center's motto is "Columbia's Gateway to NASA and Beyond", as it has a special relationship with the NASA Goddard Institute for Space Studies (GISS).

 It is a "Gateway to NASA", because the center is co-located with GISS in Columbia University's Armstrong Hall above Tom's Restaurant in New York City.

 In this historic location, Columbia and NASA scientists work together closely to understand the Earth's climate and how changes can impact society both in the
United States and around the world.

 Importantly, CCSR scientists also work with many other partners – governmental, private sector, and non-governmental organizations – to answer these
challenging scientific and socioeconomic questions (i.e., "and Beyond").

 The director of CCSR is Dr. Michael J. Puma.
</item 7>

<item 8>
Sethi–Ullman algorithm
In computer science, the Sethi–Ullman algorithm is an algorithm named after Ravi Sethi and Jeffrey D. Ullman, its inventors, for translating abstract syntax
trees into machine code that uses as few registers as possible.
</item 8>

<item 9>
Genpact
Genpact is a global business process management and services and IT corporation with key offices in New York City, United States.

 It’s listed on the New York Stock Exchange under the symbol G.In 2016, the company reported net revenues of US$2.57 billion with more than 77,000 employees in
20 countries.

 Genpact provides consulting services to hundreds of clients, including approximately one-fifth of the Fortune Global 500.
</item 9>

<item 10>
David H. Bailey
David Harold Bailey (born 1948) is a mathematician and computer scientist.

 He received his B.S. in mathematics from Brigham Young University in 1972 and his Ph.D. in mathematics from Stanford University in 1976.

 He worked for 14 years as a computer scientist at NASA Ames Research Center, but since 1998 has been at the Lawrence Berkeley National Laboratory.

 He is now officially retired, but continues as an active researcher.

 He is also a Research Associate at the University of California, Davis, Department of Computer Science.
</item 10>

<item 11>
Rochelle Buffenstein
Rochelle (Shelley) Buffenstein is a staff scientist at Calico, an Alphabet, Inc. funded research outfit investigating aging.

 Previously, she had been a professor of Physiology at theBarshop Institute for Longevity and Aging Studies at the University of Texas Health Science Center at
San Antonio.

 Her research focuses on comparative vertebrate physiology, energetics, cancer biology, and aging.

 She has worked with marsupials, mole-rats, tenrecs, bats, subterranean mammals, and primates.

 Her best known work involves exceptional aging -- specifically, why naked mole-rats live for so much longer than other rodents.

 Her lab has investigated theories of aging including oxidative damage theory, the advanced glycation end product theory, and the telomere theory.
</item 11>

<item 12>
Bell Labs
Nokia Bell Labs (formerly named AT&T Bell Laboratories, Bell Telephone Laboratories and Bell Labs) is an American research and scientific development company,
owned by Finnish company Nokia.

 Its headquarters are located in Murray Hill, New Jersey, in addition to other laboratories around the rest of the United States and in other countries.
</item 12>

<item 13>
Kenneth Hess
Kenneth Lafferty Hess (born January 22, 1953) is an engineer, author, entrepreneur, and philanthropist.

 Hess is founder and president of Science Buddies, a non-profit organization dedicated to furthering science literacy through the creation of free resources and
services for K-12 students, teachers, and families.

 He holds one of the first software patents ever granted and has designed and/or developed dozens of commercial software, content, and Internet products,
including Family Tree Maker, one of the all-time best-selling home software programs.

 Among his awards are a "PC Magazine" Editor's Choice, "PC Magazine" Top 100 Web Site, a Software Publishing Association Codie, and a "Science" Prize for Online
Resources in Education (SPORE).
</item 13>

<item 14>
Blue Origin
Blue Origin is an American privately funded aerospace manufacturer and spaceflight services company set up by Amazon.com founder Jeff Bezos with its
headquarters in Kent, Washington.

 The company is developing technologies to enable private human access to space with the goal to dramatically lower costs and increase reliability.

 Blue Origin is employing an incremental approach from suborbital to orbital flight, with each developmental step building on its prior work.

 The company motto is ""Gradatim Ferociter"", Latin for "Step by Step, Ferociously".

 Blue Origin is developing a variety of technologies, with a focus on rocket-powered Vertical Takeoff and Vertical Landing (VTVL) vehicles for access to
suborbital and orbital space.

 The company's name refers to the blue planet, Earth, as the point of origin.
</item 14>

<item 15>
Joshua Bloom
Joshua Simon Bloom (born June 8, 1974 in Washington, D.C.) is an American astrophysicist, full professor of astronomy at the University of California, Berkeley,
and was the CTO and co-founder of the machine-learning company wise.io (acquired by General Electric, 2016).

 He received a Bachelor of Arts in astronomy and astrophysics and physics from the Harvard College in 1996, an M.Phil from Cambridge University in 1997, and a
PhD in astronomy from the California Institute of Technology in 2002.

 He was a Junior Fellow of the Harvard Society of Fellows from 2002 to 2005.

 His astronomy research focuses on gamma-ray bursts and other astrophysical transients such as supernovae and tidal disruption events.

 He is author of the book "What Are Gamma-Ray Bursts?"

 published by Princeton University Press in 2011.
</item 15>

<item 16>
Ravi Sethi
Ravi Sethi (born 1947) is an Indian computer scientist retired from Bell Labs and president of Avaya Labs Research.

 He also serves as a member of the National Science Foundation's Computer and Information Science and Engineering (CISE) Advisory Committee.

 He is best known as one of three authors of the classic computer science textbook "", also known as the "Dragon Book".
</item 16>

<item 17>
Franz Josef Och
Franz Josef Och (November 2, 1971) is a German computer scientist.

 He is currently working at Grail (an Illumina company) as Head of Data Science.

 Prior to this he was Chief Data Scientist at Human Longevity Inc., and earlier worked for Google as a Distinguished Research Scientist and head of machine
translation based at Google's Mountain View, California, headquarters south of San Francisco.
</item 17>

<item 18>
Umesh Varshney
Umesh Varshney (born 1957) is an Indian molecular biologist, academician and the head of the "Prof.Umesh Varshney's Lab" at the Indian Institute of Science,
Bengaluru.

 He is a J. C. Bose National Fellow of the Department of Science and Technology and is known for his studies on protein synthesis and DNA repair in "Escherichia
coli" and Mycobacterium tuberculosis.

 An elected fellow of the Indian Academy of Sciences, Indian National Science Academy and the National Academy of Sciences (India), he is also a recipient of
the National Bioscience Award for Career Development of the Government of India.

 The Council of Scientific and Industrial Research, the apex agency of the Government of India for scientific research, awarded him the Shanti Swarup Bhatnagar
Prize for Science and Technology, one of the highest Indian science awards, in 2001, and then in 2014 with the G. N. Ramachandran Gold Medal for Excellence in
Biological Sciences & Technology for his contributions to biological sciences.
</item 18>

<item 19>
Von Braun Center for Science &amp; Innovation
The Von Braun Center for Science & Innovation (VCSI ) is a non-profit research and development organization based in Huntsville, Alabama and is named for
pioneering aerospace engineer Wernher von Braun.

 VCSI is affiliated with NASA, Department of Defense and other federal government agencies.
</item 19>

<item 20>
Mark Krikorian
Mark Krikorian has been the executive director of the Center for Immigration Studies, a think-tank in Washington, D. C., since 1995.

 The Center describes itself as an "independent, non-partisan research organization" in Washington, D. C., that examines and critiques the impact of immigration
on the United States.

 Animated by a "pro-immigrant, low-immigration vision which seeks fewer immigrants, but a warmer welcome for those admitted", the Center was established in 1985
to provide immigration research.

 Krikorian is a regular contributor to the conservative publication "National Review", and is a regular participant at "National Review Online's" "The Corner."
</item 20>
=== END ITEM id=2c4b3c9ce145468e ===
