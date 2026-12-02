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

=== ITEM id=fd150bcf8ba3424c ===
Gold sentences and facts:
Sentence 0: Taxpayers in the United States may face various penalties for failures related to Federal , state , and local tax matters . The Internal Revenue Service ( IRS ) is primarily responsible for charging these penalties at the Federal level . The IRS can assert only those penalties specified imposed under Federal tax law . State and local rules vary widely , are administered by state and local authorities , and are not discussed herein .
  Fact 0.0: Taxpayers in the United States may face various penalties for failures related to federal tax matters
  Fact 0.1: Taxpayers in the United States may face various penalties for failures related to state tax matters
  Fact 0.2: Taxpayers in the United States may face various penalties for failures related to local tax matters
  Fact 0.3: The Internal Revenue Service (IRS) is primarily responsible for charging these penalties at the federal level
  Fact 0.4: The IRS can assert only those penalties specified under federal tax law
  Fact 0.5: State and local tax penalty rules vary widely
  Fact 0.6: State and local tax penalty rules are administered by state and local authorities
  Fact 0.7: State and local tax penalty rules are not discussed in the source text

Retrieved items:
<item 1>
IRS penalties
IRS penalties - wikipedia IRS penalties Jump to : navigation , search This article is part of a series on Taxation in the United States of America Federal
taxation ( show ) Alternative minimum tax Capital gains tax Corporate tax Estate tax Excise tax Gift tax Income tax Payroll tax Internal Revenue Service ( IRS )
Internal Revenue Code ( IRC ) IRS tax forms Revenue by state History Constitutional authority Taxpayer standing Court Protest Evasion State and local taxation (
show ) State income tax Property tax Sales tax Use tax Land value tax State tax levels Federal tax reform ( show ) Automated payment transaction tax 9 -- 9 -- 9
Competitive Tax Plan Efficient Taxation of Income FairTax Flat tax Hall -- Rabushka flat tax Kemp Commission Taxpayer Choice Act USA Tax Value added tax Border
- adjustment tax United States portal Taxpayers in the United States may face various penalties for failures related to Federal , state , and local tax matters
. The Internal Revenue Service ( IRS ) is primarily responsible for charging these penalties at the Federal level . The IRS can assert only those penalties
specified imposed under Federal tax law . State and local rules vary widely , are administered by state and local authorities , and are not discussed herein .
</item 1>

<item 2>
IRS penalties
Some of these taxes require purchase of tax stamps or other evidence of advance payment of tax . Some require collection of the tax by retailers . An assortment
of penalties apply to manufacturers and retailers not complying with the particular rules . In addition , certain penalties are imposed in the form of an excise
tax . Pension and benefit plans must pay a tax for a variety of failures . Charities and private foundations must pay an excise tax on prohibited transactions
and other failures . Tax fraud penalties ( edit ) Intentional filing of materially false tax returns is a criminal offence . A person convicted of committing
tax fraud , or aiding and abetting another in committing tax fraud , may be subject to forfeiture of property and / or jail time . Conviction and sentencing is
through the court system . Responsibility for prosecution falls to the U.S. Department of Justice , not the Internal Revenue Service . Penalties may be assessed
against tax protesters who raise arguments that income tax laws are not valid , or who otherwise file frivolous returns or court petitions .
</item 2>

<item 3>
IRS penalties
This penalty of 20 % or 40 % of the increase in tax is due in the case of substantial understatement of tax , substantial valuation misstatements , transfer
pricing adjustments , or negligence or disregard of rules or regulations . For example , a valuation overstatement can result in a 30 % penalty on the amount of
tax owed . Special rules apply for each of these types of errors under which the penalty may be waived . Penalties in connection with information returns ( edit
) Certain types of returns , called `` information returns , '' do not require payment of tax . These include forms filed by employers to report wages ( Form W
- 2 ) and businesses to report certain payments ( Form 1099 series instructions ) . The penalty for failures related to these forms is a dollar amount per form
not timely filed , and the amount of penalty increases with the degree of lateness . The current maximum penalty for these forms is $50 . Many of the forms must
be filed electronically , and filing on paper is considered non-filing . Late filing of returns of partnership income ( Form 1065 ) can result in penalties of
$195 per month per partner , up to a maximum of 12 months .
</item 3>

<item 4>
IRS penalties
Penalty for Failure to Timely Pay Tax : If a taxpayer fails to pay the balance due shown on the tax return by the due date ( even if the reason of nonpayment is
a bounced check ) , there is a penalty of 0.5 % of the amount of unpaid tax per month ( or partial month ) , up to a maximum of 25 % . Penalty for Failure to
Timely Pay After Issuance of Notice : If a taxpayer fails to pay any additional tax assessed by the IRS ( usually as a result of an audit ) the taxpayer may be
liable for a penalty equal to 0.5 % for each month ( or partial month ) during which the failure continues , if the amount is not paid within 21 calendar days
after the date of an IRS notice demanding the payment . If both the failure to file and the failure to pay penalties apply during the same month , then the
failure to file penalty is reduced by 0.5 % each month . The 25 % cap above applies to the 5 % late filing penalty and the 0.5 % late payment penalty together .
The late filing penalty may be waived or abated on showing of reasonable cause for failure .
</item 4>

<item 5>
Bond (finance)
situation Squeeze out Staggered board of directors Stock swap Super-majority amendment Tag - along right Takeover Reverse Tender offer Leverage Debt
restructuring Debtor - in - possession financing Financial sponsor Leveraged buyout Leveraged recapitalization High - yield debt Private equity Project finance
Valuation Accretion / dilution analysis Adjusted present value Associate company Business valuation Conglomerate discount Cost of capital Weighted average
Discounted cash flow Economic Value Added Enterprise value Fairness opinion Financial modeling Free cash flow Free cash flow to equity Market value added
Minority interest Modigliani -- Miller theorem Net present value Pure play Real options Residual income Stock valuation Sum - of - the - parts analysis Tax
shield Terminal value Valuation using multiples List of investment banks Outline of finance Debt Instruments Bonds Corporate Debenture Government Municipal
Loans Business loan Consumer lending Loan shark Payday loan Predatory lending Usury Management Bankruptcy Consolidation Management plan Relief Restructuring
Debt - snowball method Debtor - in - possession ( DIP ) financing Loan guarantee Collection Evasion Bad debt Charge - off Collection agency Compliance Debt
bondage Debtors ' prison Distraint Garnishment Phantom debt Strategic default Tax refund interception Markets Consumer Corporate Government Municipal Venture
Buyer Deposit account Fixed income Money market Securitization
</item 5>

<item 6>
IRS penalties
Jump up ^ 26 USC 6651 ( a ) ( 1 ) . Jump up ^ IRC § 6651 ( a ) ( 1 ) Jump up ^ IRC § 6651 ( a ) ( 2 ) Jump up ^ `` 1040 ( 2015 ) '' . Internal Revenue Service .
Retrieved June 28 , 2016 . Jump up ^ 26 USC 6662 . Jump up ^ 26 USC 6721 . Jump up ^ 26 CFR 301 - 6721 - 1 ( a ) ( 2 ) ( ii ) . Jump up ^ 26 USC 6698 . Jump up
^ 26 USC 6699 . Jump up ^ Technically , the Form 1120S is an income tax return , not an information return . Jump up ^ 26 USC 3101 - 3406 . Jump up ^ 26 USC
6672 . Jump up ^ 26 USC 3504 . Jump up ^ See , e.g. , United States v. St. Clair , 45 Amer . Fed . Tax Rep.
</item 6>

<item 7>
Bar examination
For example , unlike Texas and Alta California , Louisiana did not convert to common law when it was acquired by the United States , so its essay questions
require knowledge of the state 's unique civil law system . Several states whose law descends from Spanish and Mexican civil law , like Texas and California ,
require all bar exam applicants to demonstrate knowledge of community property law . Pennsylvania , with a history of federal tax evasion ( e.g. , the Whiskey
Rebellion ) , tests federal income tax law , while New Jersey , with a history of discriminatory zoning ( resulting in the controversial Mount Laurel doctrine )
, tests zoning and planning law . Washington , South Dakota , and New Mexico each test Indian law , because of their relatively large populations of Native
Americans and large numbers of Indian reservations . Most states test knowledge of the law of negotiable instruments and secured transactions ( Articles 3 and 9
of the Uniform Commercial Code ) , but Alaska , California , Minnesota , and Pennsylvania do not ; they have recognized that the vast majority of criminal ,
personal injury , and family lawyers will never draft a promissory note or litigate the validity of a security interest .
</item 7>

<item 8>
United Kingdom corporation tax
Appeals on points of law may be made to the High Court ( Court of Session in Scotland ) , then the Court of Appeal , and finally , with leave , to the House of
Lords . However , decisions of fact are binding and can only be appealed if no reasonable Commissioner could have made that decision . Once an enquiry is closed
, or the time for opening an enquiry has passed , HMRC can only re-open a prior year if they become aware of an issue which they could not reasonably have known
about at the time , or in instances of fraud or negligence . In fraud or negligence cases , they can re-open cases from up to 20 years ago . After an HMRC
enquiry closes , or after final determination of an issue by the courts , the taxpayer has 30 days to amend their return , and make additional claims and
elections , if appropriate , before the assessment becomes final and conclusive . If there is no enquiry , the assessment becomes final and conclusive once the
period in which the Revenue may open an enquiry passes . Relief from double taxation ( edit ) There is a risk of double taxation whenever a company receives
income that has already been taxed .
</item 8>

<item 9>
IRS penalties
Jump up ^ 26 USC 6702 26 USC 6673 . Jump up ^ 26 USC 6700 . Jump up ^ 26 USC 6707A . Jump up ^ See the discussions in IRS Publication 5 . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=IRS_penalties&oldid=806448986 '' Categories : Taxation in the United States Tax evasion in the United States Talk
Contents About Wikipedia Add links This page was last edited on 22 October 2017 , at 02 : 49 . Text is available under the Creative Commons Attribution -
ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark
of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 9>

<item 10>
IRS penalties
U.S. corporations more than 25 % owned , directly or indirectly , by foreign persons must file Form 5472 to report such ownership and all transactions with
related parties . Failure to timely file carries a $10,000 penalty per required form . This penalty may be increased by $10,000 per month per form for continued
failure to file . In addition , taxpayers who fail to report changes in foreign taxes used as credits against Federal income tax may be subject to penalties .
U.S. citizen or resident taxpayers ( including entities ) who are beneficiaries of a foreign trust or make transfers of property to a foreign trust must report
information about the transfer and the trust or corporation . Failure to timely report on Form 3520 or Form 3520 - A may result in penalties of up to 35 % .
Similar transferors to foreign corporations failing to file Form 926 may face penalties of 10 % of the value of the transfer , up to $100,000 . Excise taxes as
penalties ( edit ) Federal excise taxes are imposed on a variety of goods and services . Some of these taxes require purchase of tax stamps or other evidence of
advance payment of tax .
</item 10>

<item 11>
IRS penalties
Tax adviser penalties ( edit ) Penalties also apply to people who promote tax shelters or who fail to maintain and disclose lists of reportable transactions
their customers or clients for those transactions . These monetary penalties can be severe . Judicial appeal of penalties ( edit ) Most penalties are subject to
judicial review . However , the courts rarely modify assessment of the penalties and interest for underestimate or late payment . Further reading ( edit )
Meldman , Robert E. , Federal Taxation Practice and Procedure , ISBN 978 - 0 - 8080 - 1647 - 2 , Chapters 9 and 18 Shafiroff , Ira L. , Internal Revenue Service
Practice and Procedure Deskbook , Kindle edition ( no ISBN ) , or hardcover ISBN 978 - 0 - 87224 - 109 - 1 Pratt , Kulsrud , et al , Federal Taxation , 2006
Edition ISBN 978 - 0 - 7593 - 5175 - 2 , pages 2 -- 6 through 2 - 15 .
</item 11>

<item 12>
United Kingdom corporation tax
These 4.7 % of active companies are responsible for 75 % of all corporation tax receipts . Around 224,000 companies paid the small companies rate , with 34,000
benefiting from marginal relief . 264,000 were in the starting rate , with 269,000 benefiting from the lower band of marginal relief . The total revenue was £
41.9 bn from 831,885 companies . Only 23480 companies had a liability in excess of £ 100,000 . HM Revenue and Customs powers of enquiry ( edit ) HMRC has one
year from the normal filing date , which is itself one year after the end of the period of account , to open an enquiry into the return . This period is
extended if the return is filed late . The enquiry continues until all issues that HMRC wish to enquire about a return are dealt with . However , a company can
appeal to the Commissioners of Income Tax to close an enquiry if they feel there is undue delay . If either side disputes the amount of tax that is payable ,
they may appeal to either the General or Special Commissioners of Income Tax .
</item 12>

<item 13>
IRS penalties
Willis , Hoffman , et al , South - Western Federal Taxation , 2009 Edition ISBN 978 - 0 - 324 - 66052 - 4 , pages 26 -- 13 through 26 - 19 . References ( edit )
Jump up ^ Most of the penalty rules are in Chapters 68 through 75 of the Internal Revenue Code , sections 6651 through 7344 . 26 USC Subtitle F . Jump up ^ Alan
J. Tarr , J.D. , LL. M. ( Taxation ) & Pamela Jensen Drucker , J.D. , LL. M. ( Taxation ) , Civil Tax Penalties , U.S. Income Portfolios , Vol. 634 ( 2d ed.
2012 ) , Bloomberg BNA . Jump up ^ 26 USC 6654 . Jump up ^ 26 USC 6651 ( a ) ( 3 ) . Jump up ^ See IRS Tax Topic 653 . Jump up ^ 26 USC 6651 ( a ) ( 1 ) .
</item 13>

<item 14>
IRS penalties
This charge has two components : an interest charge , computed as described above , and second a penalty of 0.5 % per month applied to the unpaid balance of tax
and interest . The 0.5 % penalty is capped at 25 % of the total unpaid tax . The underestimate penalty and interest on late payment are automatically assessed .
Penalties for failure to timely file returns or timely pay tax ( edit ) Penalty for Failure to Timely File Return : If a taxpayer is required to file an income
or excise tax return and fails to timely do so , a late filing penalty may be assessed . The penalty is 5 % of the amount of unpaid tax per month ( or partial
month ) the return is late , up to a maximum of 25 % . A minimum penalty of $205 may apply for returns over 60 days late . The minimum penalty is the lesser of
$205 or 100 % of the tax due on the return .
</item 14>

<item 15>
IRS penalties
The late filing penalty may be waived or abated on showing of reasonable cause for failure . The failure to file penalty is imposed and starts to accrue
interest from the due date of the return . The failure to pay penalty is imposed when a taxpayer pays the taxes after payment was due , computed from the date
prescribed for paying the tax . The Internal Revenue Service advises that if the taxpayer wants to compute the penalty for failure to timely file and the
penalty for failure to timely pay the tax shown on the return , or the interest , and to pay those items at the time the return is filed , the taxpayer can ``
identify and enter the amount in the bottom margin '' on the second page of Form 1040 . The IRS advises that the taxpayer `` not include interest or penalties (
other than the estimated tax penalty ) '' in the `` Amount Owed '' line of the form . Accuracy related penalties ( edit ) If amounts reported on an income tax
return are later adjusted by the IRS and a tax increase results , an additional penalty may apply .
</item 15>

<item 16>
IRS penalties
Similar penalties may apply to an income tax return ( Form 1120S ) for an S corporation return . 100 % penalty on unpaid withholding taxes ( edit ) Employers
are required to withhold income and social security taxes from wages paid to employees , and to pay these amounts promptly to the government . A penalty of 100
% of the amount not paid over ( plus liability for paying the withheld amounts ) may be collected without judicial proceedings from each and every person who
had custody and control of the funds and did not make the payment to the government . This applies to company employees and officers as individuals , as well as
to companies themselves . There have been reported cases of the IRS seizing houses of those failing to pay over employee taxes . Penalties for failure to
provide foreign information ( edit ) Taxpayers who are shareholders of controlled foreign corporations must file Form 5471 with respect to each such controlled
foreign corporation . Penalties for failure to timely file are $10,000 to $50,000 per form , plus possible loss of foreign tax credits . U.S.
</item 16>

<item 17>
IRS penalties
Clair , 45 Amer . Fed . Tax Rep. 2d 80 - 1528 , 80 - 1 U.S. Tax Cas . ( CCH ) ¶ 9364 , ( N.D. Texas 1980 ) , in which the court upheld seizure of the taxpayer
's personal residence for failure to pay over withholding taxes payable by the company . Jump up ^ 26 USC 6038 . Jump up ^ 26 USC 6038A . Jump up ^ 26 USC 6689
. Jump up ^ 26 USC 6677 . Jump up ^ 26 USC 6038B . Jump up ^ Subtitle D of 26 USC . Jump up ^ Manufacturers Taxes , IRS Jump up ^ 26 USC 4971 - 4980G Jump up ^
26 USC 4911 , 4912 and 26 USC 4940 - 4948 . Jump up ^ 26 USC 7301 - 7328 . Jump up ^ 26 USC 7201 - 7217 . Jump up ^ 26 USC 6702 26 USC 6673 .
</item 17>

<item 18>
IRS penalties
Penalties may be monetary or may involve forfeiture of property . Criminal penalties may include jail time , but are imposed only by a federal judge after a
defendant is convicted . Most monetary penalties are based on the amount of tax not properly paid . Penalties may increase with the period of nonpayment . Some
penalties are fixed dollar amounts or fixed percentages of some measure required to be reported . Excise taxes used as penalties are imposed in the Code
sections relating to particular kinds of transactions . Some penalties may be waived or abated where the taxpayer shows reasonable cause for the failure .
Penalties apply for failures to file income tax returns or information returns , or for filing incorrect returns . Some penalties may be very minor . Penalties
apply for certain types of errors on tax returns , and may be substantial . Some penalties are imposed as excise taxes on particular transactions . Certain
other penalties apply for other types of failures . Certain acts may result in forfeiture of property of the taxpayer . There are over 150 kinds of civil
penalties in the U.S. Internal Revenue Code , ranging in severity which is reflected in the amount of the applicable fines .
</item 18>

<item 19>
United Kingdom corporation tax
If a company fails to submit a return by then , it is liable to penalties . HMRC may then issue a determination of the tax payable , which can not be appealed
-- however , in practice they wait until a further six months have elapsed . Also , the most common claims and elections that may be made by a company have to
be part of its tax return , with a time limit of two years after the end of the accounting period . This means that a company submitting its return more than
one year late suffers not only from the late filing penalties , but also from the inability to make these claims and elections . From 2004 there has been a
requirement for new companies to notify HM Revenue & Customs of their formation , although HMRC receives notifications of new company registrations from
Companies House . Companies will then receive an annual notice CT603 , approximately 1 -- 2 months after the end of the company 's financial period , notifying
it to complete an annual return . This must also include the company 's annual accounts , and possibly other documents , such as auditors ' reports , that are
required for certain companies .
</item 19>

<item 20>
IRS penalties
Internal Revenue Code , ranging in severity which is reflected in the amount of the applicable fines . Contents ( hide ) 1 Underestimate and late payment
penalties 2 Penalties for failure to timely file returns or timely pay tax 3 Accuracy related penalties 4 Penalties in connection with information returns 5 100
% penalty on unpaid withholding taxes 6 Penalties for failure to provide foreign information 7 Excise taxes as penalties 8 Tax fraud penalties 9 Tax adviser
penalties 10 Judicial appeal of penalties 11 Further reading 12 References Underestimate and late payment penalties ( edit ) Taxpayers are required to have
withholding of tax or make quarterly estimated tax payments before the end of the tax year . Because accurate estimation requires accurate prediction of the
future , taxpayers sometimes underestimate the amount due . The penalty for paying too little estimated tax or having too little tax withheld is computed with
interest on the amount that should have been , but was not , paid . Where a taxpayer has filed an income or excise tax return that shows a balance due but does
not pay that balance by the due date of the return ( without extensions ) , a different charge applies .
</item 20>
=== END ITEM id=fd150bcf8ba3424c ===

=== ITEM id=21d6d1323e920ad8 ===
Gold sentences and facts:
Sentence 0:  Levitt & Sons developed the Monmouth Heights section from 1965-1969.
  Fact 0.0: Levitt & Sons developed the Monmouth Heights section from 1965 to 1969.
Sentence 1:  The company is most famous for having built the town of Levittown, New York.
  Fact 1.0: Levitt & Sons is most famous for having built the town of Levittown, New York.

Retrieved items:
<item 1>
Oakland Mills, New Jersey
Oakland Mills is an unincorporated community located within Manalapan Township in Monmouth County, New Jersey, United States.

 The area is named for Oakland Mill, a mill along the Manalapan Brook operated by the Boo family.

 Some areas within the Manalapan Brook valley and surround forestland are preserved while the remainder of the area surrounding Oakland Mills has since been
developed into housing developments.
</item 1>

<item 2>
Newark Bay
Newark Bay is a tidal bay at the confluence of the Passaic and Hackensack Rivers in northeastern New Jersey.

 It is home to the Port Newark-Elizabeth Marine Terminal, the largest container shipping facility in Port of New York and New Jersey, the third largest and one
of the busiest in the United States.

 An estuary, it is periodically dredged to accommodate ocean-going ships.
</item 2>

<item 3>
Monmouth Heights at Marlboro, New Jersey
Monmouth Heights at Marlboro is an unincorporated community located within Marlboro Township in Monmouth County, New Jersey, United States.

 The housing development was created in the 1960s by Levitt & Sons though some protests occurred by long-time residents of Marlboro Township at the time of its
creation.

 The community is located along New Jersey Route 79 across the highway from Marlboro High School.
</item 3>

<item 4>
Riverview, New Brunswick
Riverview is a Canadian town in Albert County, New Brunswick, Canada.

 Riverview is located on the south side of the Petitcodiac River, across from the larger cities of Moncton and Dieppe.

 Riverview has an area of 34 km2 , and a population density of 564.6 PD/km2 .

 Riverview's slogan is "A Great Place To Grow".

 With a population of 19,667, Riverview is the fifth largest municipality in New Brunswick, having a larger population than the cities of Edmundston, Bathurst,
Campbellton, and Miramichi, despite its designation of "town".
</item 4>

<item 5>
Nassau Herald
The Nassau Herald is a weekly newspaper serving the Five Towns communities of Nassau County – Lawrence, Woodmere, Hewlett, Cedarhurst, Inwood and Atlantic
Beach.

 It is part of the Long Island Herald newspaper chain, which includes The Jewish Star and The Oyster Bay Guardian is owned by Richner Communications, and covers
Nassau County, New York.
</item 5>

<item 6>
Monmouth Heights at Manalapan, New Jersey
Monmouth Heights at Manalapan is an unincorporated community located within Manalapan Township in Monmouth County, New Jersey, United States.

 Levitt & Sons developed the Monmouth Heights section from 1965-1969.

 Residents of the 685 homes in the development are required to join the Monmouth Heights Community Association, which provides pools and other amenities.
</item 6>

<item 7>
Hanbys Corner, Delaware
The last Hanby to occupy the property, Albert T. Hanby (1881-1947), another son of Samuel, attended West Chester State College before getting his law degree
from Penn Law School.

 Albert became a Philadelphia lawyer and left his farm at Hanby's Corner to be used for the good of "all the children in Delaware".

 He and his wife created a foundation in 1945 to protect the property from further development.

 Today the YMCA operates their Hanby Camp there, and the trust provide scholarships for kids who might not otherwise be able to attend.

 In 2007 that support was over $70,000.
</item 7>

<item 8>
Ellendale, Delaware
Ellendale is a town in Sussex County, Delaware, United States.

 The population was 381 at the 2010 census, an increase of 16.5% since 2000.

 It is part of the Salisbury, Maryland-Delaware Metropolitan Statistical Area.

 Ellendale is the "Gateway to Delaware's Resort Beaches" because it is the town located on U.S. Highway 113, the resort area's westernmost border, and Delaware
Route 16, the resort area's northernmost border with the eastern border being the Delaware Bay and Atlantic Ocean and the southern border being the state line
with Maryland.

 Ellendale is home to the Philadelphia Bible College and the Harbor Christian Academy.
</item 8>

<item 9>
HMS Monmouth
Seven ships of the Royal Navy have been named HMS "Monmouth".

 Monmouth was the name of a castle and is now the name of a town in Wales; the name also recognises James Scott, 1st Duke of Monmouth, the "Black Duke".

 The first HMS "Monmouth" was named after the town but whilst the second one was being used the Monmouth Rebellion took place and this caused some concern to
the crew.

 Since that time, all of "Monmouth"s have had their names painted in black and the name and the crest are covered because of the shame of the Duke of Monmouth's
execution.

 Today the officers of the latest HMS "Monmouth" carry black handkerchiefs and the ship is known as the Black Duke.

 However the town of Monmouth still gives the freedom of the town to the ship's crew and talks of the "enduring link" between the town and the ship.
</item 9>

<item 10>
Hanbys Corner, Delaware
Hanbys Corner is an unincorporated community in New Castle County, Delaware, United States.

 It is located at the intersection of Delaware Route 3 (Marsh Road) and Delaware Route 92 (Naamans Road), in Brandywine Hundred.

 The area is named for Richard G. Hanby, who first purchased the 125 acre parcel from the descendants of William Penn in 1753.

 His descendants included several notable figures in the local political scene including Samuel Winfield Hanby (1817-1892) who was elected as a State
Representative in 1874, Jacob Klose Hanby (1839-1932) who was Samuel's son and was elected State Representative in 1904, Robert Johnson Hanby (1834-1898), who
served in the 124th PA infantry during the Civil War and was elected State Senator in 1896, and Florence Wood Hanby (1870-1963), who was Robert's
daughter-in-law and was the first woman elected to the Delaware House of Representatives in 1924.

 In addition Wayne Hanby and James Hanby have both served as Justices of the Peace for New Castle County.
</item 10>

<item 11>
Riverton, New York
Riverton, New York was a planned community built in 1973 in the town of Henrietta, New York, along the Genesee River.

 Riverton was seventh of the thirteen communities receiving Federal guarantee assistance from HUD as part of their New Communities Program created by the Urban
Growth and New Community Development Act of 1970.

 $12 million was earmarked for the community.

 Riverton was supposed to encompass a 2335 acre land area bordered on the north by the New York State Thruway, on the west by the Genesee River, on the east by
East River Rd., and on the south by the Rush-Henrietta town line, with some development continuing east along Erie Station Rd.

 Original plans called for construction to occur for a 16-year period and eventually house over 25,000 people, with the community including an 18-hole golf
course, 12 swimming pools, 3 artificial lakes, a marina on the Genesee, and commercial and industrial centers.

 However, only a small portion of this was built along Scottsville-West Henrietta Rd.
</item 11>

<item 12>
Ridgefield Park station
Ridgefield Park Station, also known as West Shore Station, was railroad station in Ridgefield Park, New Jersey at the foot of Mount Vernon Street served by the
New York, Susquehanna and Western Railroad (NYSW) and the West Shore Railroad, a division of New York Central (NYCRR) The New York, Ontario and Western Railway
(NYO&W) had running rights along the West Shore and sometimes stopped at Ridgefield Park.

 First opened in 1883 it was one of three passenger stations in the village, the others being the Little Ferry Station to the south and Westview Station to the
north.

 The station house, built at a cost $100,000 opened in 1927.

 Southbound service crossed Overpeck Creek and continued to terminals on the Hudson River waterfront where there was connecting ferry service across the Hudson
River to Manhattan.

 Northbound near Bogota the parallel NYSW and West Shore lines diverge and continue into northern New Jersey, Pennsylviania, and upstate New York.

 Passenger service ended in 1966.
</item 12>

<item 13>
Taylors Mills, New Jersey
Taylors Mills is an unincorporated community located within Manalapan Township in Monmouth County, New Jersey, United States.

 The main road that runs through the area is named for the community, Taylors Mills Road.
</item 13>

<item 14>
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
</item 14>

<item 15>
Toland, Pennsylvania
Toland is an unincorporated community in Cumberland County, Pennsylvania, United States.

 The very small village is located on Pine Grove Road, east of Mountain Creek Campground.

 Michaux State Forest, the site of Laurel Lake, Fuller Lake and Pine Grove Furnace State Park lie a few miles to the west near the intersection of Pine Grove
Road and PA route 233.

 Toland has a mailing address of Gardners Pennsylvania, because the size of the community doesn't warrant a post-office, nor an official incorporated name.

 What is now a sand pit operation was originally a clay bank mining operation that was the reason for the location of the village of Toland.

 Less than 50 people reside in the close-knit community, which was built for the clay bank company workers in the first quarter of the 20th century.

 The original community of Toland, Pennsylvania consisted of 11 duplex houses, built side by side along Pine Grove Road, with less than 0.17 of an acre of land
to each.

 Additional homes have been built since.

 When the community was originally built there was only a common well with a hand pump for all of the families to draw from.
</item 15>

<item 16>
Levitt &amp; Sons
Levitt & Sons was a real estate development company founded by Abraham Levitt and later managed by his son William Levitt.

 The company is most famous for having built the town of Levittown, New York.

 The company's designs and building practices totally revolutionized the entire Home Building Industry and altered America's landscape with massive suburban
communities.
</item 16>

<item 17>
Province of New Jersey
The Province of New Jersey was one of the Middle Colonies of Colonial America and became the U.S. state of New Jersey in 1776.

 The province had originally been settled by Europeans as part of New Netherland, but came under English rule after the surrender of Fort Amsterdam in 1664,
becoming a proprietary colony.

 The English then renamed the province after the Isle of Jersey in the English Channel.

 The Dutch Republic reasserted control for a brief period in 1673–1674.

 After that it consisted of two political divisions, East Jersey and West Jersey, until they were united as a royal colony in 1702.

 The original boundaries of the province were slightly larger than the current state, extending into a part of the present state of New York, until the border
was finalized in 1773.
</item 17>

<item 18>
Manhasset Stable
The Manhasset Stable was the "nom de course" for an American Thoroughbred horse racing stable established in the early 1930s by Joan Whitney Payson, founder of
the New York Mets baseball team and a member of the prominent New York City Whitney family who have been major figures in the sport for more than one hundred
years.

 Joan Payson named the stable for Manhasset, New York where she grew up.
</item 18>

<item 19>
Great Neck, New York
Great Neck is a region on Long Island, New York, that covers a peninsula on the North Shore of Long Island, which includes the villages of Great Neck, Great
Neck Estates, Great Neck Plaza, and others, as well as an area south of the peninsula near Lake Success and the border territory of Queens.

 The incorporated village of Great Neck had a population of 9,989 at the 2010 census, while the larger Great Neck area comprises a residential community of some
40,000 people in nine villages and hamlets in the town of North Hempstead, of which Great Neck is the northwestern quadrant.

 Great Neck has five ZIP Codes (11020–11024), and one school district.
</item 19>

<item 20>
Riverton, New York
However, only a small portion of this was built along Scottsville-West Henrietta Rd.

 Created as part of the community were Riverton Knolls, a moderately priced townhouse subdivision, the Riverton Golf Club, a small 9-hole golf course, and the
Riverton Park, which included a playground, baseball diamond, river front benches, walking trail, and a volleyball court.

 Also nestled in a bend in the Genesee was a 28 acre forested nature park.
</item 20>
=== END ITEM id=21d6d1323e920ad8 ===

=== ITEM id=50e5394aa97614de ===
Gold sentences and facts:
Sentence 0: The Whistleblower Protection Act of 1989 , Pub. L. 101 - 12 as amended , is a United States federal law that protects federal whistleblowers who work for the government and report agency misconduct . A federal agency violates the Whistleblower Protection Act if agency authorities take ( or threaten to take ) retaliatory personnel action against any employee or applicant because of disclosure of information by that employee or applicant . Whistleblowers may file complaints that they believe reasonably evidences a violation of a law , rule or regulation ; gross mismanagement ; gross waste of funds ; an abuse of authority ; or a substantial and specific danger to public health or safety .
  Fact 0.0: The Whistleblower Protection Act of 1989 is Pub. L. 101-12, as amended.
  Fact 0.1: The Whistleblower Protection Act of 1989 is a United States federal law.
  Fact 0.2: The Whistleblower Protection Act protects federal whistleblowers who work for the government and report agency misconduct.
  Fact 0.3: A federal agency violates the Whistleblower Protection Act if agency authorities take, or threaten to take, retaliatory personnel action against any employee or applicant.
  Fact 0.4: The retaliatory personnel action must be because of disclosure of information by that employee or applicant.
  Fact 0.5: Whistleblowers may file complaints that they believe reasonably evidence a violation of a law, rule or regulation.
  Fact 0.6: Whistleblowers may file complaints that they believe reasonably evidence gross mismanagement.
  Fact 0.7: Whistleblowers may file complaints that they believe reasonably evidence gross waste of funds.
  Fact 0.8: Whistleblowers may file complaints that they believe reasonably evidence an abuse of authority.
  Fact 0.9: Whistleblowers may file complaints that they believe reasonably evidence a substantial and specific danger to public health or safety.

Retrieved items:
<item 1>
Whistleblower Protection Act
November 7 , 2014 . Retrieved April 27 , 2016 . Jump up ^ https://obamawhitehouse.archives.gov/sites/default/files/image/ppd-19.pdf Jump up ^ WHISTLEBLOWER
PROTECTION ENHANCEMENT ACT OF 2012 REPORT OF THE COMMITTEE ON HOMELAND SECURITY AND GOVERNMENTAL AFFAIRS , UNITED STATES SENATE TO ACCOMPANY S. 743 . April 19 ,
2012 Jump up ^ https://www.gpo.gov/fdsys/pkg/CRPT-112srpt155/pdf/CRPT-112srpt155.pdf Jump up ^ `` H.R. 4197 - Summary '' . United States Congress . Retrieved
July 15 , 2014 . Jump up ^ `` H.R. 4197 - All Actions '' . United States Congress . Retrieved July 15 , 2014 . Jump up ^ Joe Davidson . How FBI blocks
whistleblower fighting dismissal ; new bill could help others . Washington Post 2 Feb 2016 .
</item 1>

<item 2>
Whistleblower Protection Act
Contents ( hide ) 1 Authorized Federal Agencies 2 Legal Cases 3 Whistleblower Protection Enhancement Act and Presidential Policy Directive 19 4 Related
legislation 5 See also 6 References 7 External links Authorized federal agencies ( edit ) The Office of Special Counsel investigates federal whistleblower
complaints . In October 2008 , then - special counsel Scott Bloch resigned amid an FBI investigation into whether he obstructed justice by illegally deleting
computer files following complaints that he had retaliated against employees who disagreed with his policies . Then - Senator Barack Obama made a campaign vow
to appoint a special counsel committed to whistleblower rights . It was not until April 2011 that President Obama 's appointee Carolyn Lerner was confirmed by
the Senate . Today , the primary mission of OSC is to safeguard the merit system by protecting federal employees and applicants from prohibited personnel
practices , especially reprisal for whistleblowing . The Merit Systems Protection Board , a quasi-judicial agency that adjudicates whistleblower complaints ,
uses appointed administrative law judges who often back the government . Since 2000 , the board has ruled for whistleblowers just three times in 56 cases
decided on their merits , according to a Government Accountability Project analysis .
</item 2>

<item 3>
Whistleblower Protection Act
Legislative history Introduced in the Senate as S. 20 by Carl Levin ( D -- MI ) on January 25 , 1989 Passed the Senate on March 16 , 1989 ( 97 - 0 , Roll call
vote 24 , via Senate.gov ) Passed the House on March 21 , 1989 ( Agreed voice vote ) Signed into law by President George H.W. Bush on April 10 , 1989 The
Whistleblower Protection Act of 1989 , Pub. L. 101 - 12 as amended , is a United States federal law that protects federal whistleblowers who work for the
government and report agency misconduct . A federal agency violates the Whistleblower Protection Act if agency authorities take ( or threaten to take )
retaliatory personnel action against any employee or applicant because of disclosure of information by that employee or applicant . Whistleblowers may file
complaints that they believe reasonably evidences a violation of a law , rule or regulation ; gross mismanagement ; gross waste of funds ; an abuse of authority
; or a substantial and specific danger to public health or safety .
</item 3>

<item 4>
Whistleblower Protection Act
See also ( edit ) Whistleblower protection in United States False Claims Act Federal crime Immunity from prosecution Informant List of whistleblowers Qui tam
Testimony Turn state 's evidence White collar crime Witness Witness intimidation United States Federal Witness Protection Program United States Marshals Service
References ( edit ) Jump up ^ Public Law 101 - 12 ( 1989 ) at gpo.gov Jump up ^ Peter Eisler ( 2010 - 03 - 15 ) . `` Whistleblowers '' . USA TODAY . Jump up ^
High Court Trims Whistleblower Rights Jump up ^ McCarthy , Robert J. `` Blowing in the Wind : Answers for Federal Whistleblowers '' . William & Mary Policy
Review 3 : 184 ( 2012 ) . Jump up ^ `` Know Your Rights FAQ '' . National Whistleblowers Center . Retrieved April 27 , 2016 . Jump up ^ `` Whistleblower
protection case reaches US Supreme Court '' . Courage Foundation . November 7 , 2014 . Retrieved April 27 , 2016 .
</item 4>

<item 5>
Whistleblower Protection Act
Whistleblower Protection Act - Wikipedia Whistleblower Protection Act Jump to : navigation , search For the Act in India , see Whistle Blowers Protection Act ,
2011 . Whistleblower Protection Act Long title An Act to amend title 5 , United States Code , to strengthen the protections available to Federal employees
against prohibited personnel practices , and for other purposes . Nicknames Whistleblower Protection Act of 1989 Enacted by the 101st United States Congress
Effective April 10 , 1989 Citations Public law 101 - 12 Statutes at Large 103 Stat. 16 Codification Titles amended 5 U.S.C. : Government Organization and
Employees U.S.C. sections amended 5 U.S.C. ch. 12 § 1201 et seq . Legislative history Introduced in the Senate as S.
</item 5>

<item 6>
Whistleblower Protection Act
The most common characteristics for a court claim that are encompassed within the protection of the Act include : that the plaintiff is an employee or person
covered under the specific statutory or common law relied upon for action , that the defendant is an employer or person covered under the specific statutory or
common law relied upon for the action , that the plaintiff engaged in protected whistleblower activity , that the defendant knew or had knowledge that the
plaintiff engaged in such activity , that there was retaliatory action taken against the one doing the whistleblowing and that the unfair treatment would not
have occurred if the plaintiff had n't brought to attention the activities . Robert MacLean blew the whistle on the fact that the TSA had cut its funding for
more air marshals . In 2009 MacLean , represented by the Government Accountability Project , challenged his dismissal at the Merit Systems Protection Board , on
the grounds that `` his disclosure of the text message was protected under the Whistleblower Protection Act of 1989 , because he ' reasonably believe ( d ) '
that the leaked information disclosed ' a substantial and specific danger to public health or safety ' . ''
</item 6>

<item 7>
Whistleblower Protection Act
Specifically , the Federal Circuit has wrongly accorded a narrow definition to the type of disclosure that qualifies for whistleblower protection . Additionally
, the lack of remedies under current law for most whistleblowers in the intelligence community and for whistleblowers who face retaliation in the form of
withdrawal of the employee 's security clearance leaves unprotected those who are in a position to disclose wrongdoing that directly affects our national
security . '' S. 743 would address these problems by restoring the original congressional intent of the WPA to adequately protect whistleblowers , by
strengthening the WPA , and by creating new whistleblower protections for intelligence employees and new protections for employees whose security clearance is
withdrawn in retaliation for having made legitimate whistleblower disclosures . S. 743 ultimately became Pub. L. 112 - 199 ( S. Rep. 112 - 155 ) . Related
legislation ( edit ) This section needs to be updated . Please update this article to reflect recent events or newly available information . ( January 2017 ) On
July 14 , 2014 , the United States House of Representatives voted to pass the All Circuit Review Extension Act ( H.R.
</item 7>

<item 8>
Whistleblower Protection Act
Legal cases ( edit ) The U.S. Supreme Court , in the case of Garcetti v. Ceballos , 04 - 473 , ruled in 2006 that government employees do not have protection
from retaliation by their employers under the First Amendment of the Constitution when they speak pursuant to their official job duties . The U.S. Merit Systems
Protection Board ( MSPB ) uses agency lawyers in the place of administrative law judges to decide federal employees ' whistleblower appeals . These lawyers ,
dubbed `` attorney examiners , '' deny 98 % of whistleblower appeals ; the Board and the Federal Circuit Court of Appeals give great deference to their initial
decisions , resulting in affirmance rates of 97 % and 98 % , respectively .
</item 8>

<item 9>
Whistleblower Protection Act
4197 ; 113th Congress ) , a bill that gives authority to federal employees who want to appeal their judgment to any federal court , and which allows
whistleblowers to appeal to any U.S. Court of Appeals that has jurisdiction . The bill would extend from three years after the effective date of the
Whistleblower Protection Enhancement Act of 2012 ( i.e. , December 27 , 2012 ) , the period allowed for : ( 1 ) filing a petition for judicial review of Merit
Systems Protection Board decisions in whistleblower cases , and ( 2 ) any review of such a decision by the Director of the Office of Personnel Management ( OPM
) . There is also a bill in its early stages called the FBI Whistleblower Protection Enhancement Act . This bill was introduced by Senators Grassley and Leahy
in 2015 . It would protect whistleblowers in the FBI more completely from reprisals by supervisors , by assigning administrative law judges to adjudicate the
cases , and enabling FBI employees to appeal their decisions to the courts . This bill is still in the process of possibly getting passed and has individuals
cosponsoring it in March 2016 .
</item 9>

<item 10>
Whistleblower Protection Act
Obama appointed a new chairperson and vice chairperson with backgrounds as federal worker advocates , but Tom Devine of GAP says , `` It 's likely to take years
for them to turn things around . '' Currently , this office works to protect the Merit System Principles and promote an effective Federal workforce free of
Prohibited Personnel Practices . The Court of Appeals for the Federal Circuit was established under Article III of the Constitution on October 1 , 1982 . It is
the only court empowered to hear appeals of whistleblower cases decided by the merit board , has been criticized by Senator Grassley ( R - Iowa ) and others in
Congress for misinterpreting whistleblower laws and setting a precedent that is hostile to claimants . Between 1994 and 2010 , the court had ruled for
whistleblowers in only three of 203 cases decided on their merits , GAP 's analysis found . Legal cases ( edit ) The U.S.
</item 10>
=== END ITEM id=50e5394aa97614de ===

=== ITEM id=e1bd37b074e530a6 ===
Gold sentences and facts:
Sentence 0: Pago Pago International Airport (IATA: PPG, ICAO: NSTU, FAA LID: PPG) , also known as Tafuna Airport, is a public airport located 7 miles (11.3 km) southwest of the central business district of Pago Pago, in the village and plains of Tafuna on the island of Tutuila in American Samoa, an unincorporated territory of the United States.
  Fact 0.0: Pago Pago International Airport has IATA code PPG.
  Fact 0.1: Pago Pago International Airport has ICAO code NSTU.
  Fact 0.2: Pago Pago International Airport has FAA LID PPG.
  Fact 0.3: Pago Pago International Airport is also known as Tafuna Airport.
  Fact 0.4: Pago Pago International Airport is a public airport.
  Fact 0.5: Pago Pago International Airport is located 7 miles (11.3 km) southwest of the central business district of Pago Pago.
  Fact 0.6: Pago Pago International Airport is located in the village and plains of Tafuna.
  Fact 0.7: Tafuna is on the island of Tutuila.
  Fact 0.8: Tutuila is in American Samoa.
  Fact 0.9: American Samoa is an unincorporated territory of the United States.
Sentence 1: Hoonah Airport (IATA: HNH, ICAO: PAOH, FAA LID: HNH) is a state-owned public-use airport located one nautical mile (2 km) southeast of the central business district of Hoonah, Alaska.
  Fact 1.0: Hoonah Airport has IATA code HNH.
  Fact 1.1: Hoonah Airport has ICAO code PAOH.
  Fact 1.2: Hoonah Airport has FAA LID HNH.
  Fact 1.3: Hoonah Airport is a state-owned public-use airport.
  Fact 1.4: Hoonah Airport is located one nautical mile (2 km) southeast of the central business district of Hoonah.
  Fact 1.5: Hoonah is in Alaska.

Retrieved items:
<item 1>
WNG710
WNG710 (sometimes referred to as Pago Pago All Hazards) is a NOAA Weather Radio station that serves the entire United States territory island of American Samoa.

 It is programmed from the National Weather Service Forecast Office in Pago Pago.

 The station broadcasts weather and hazard information for the Eastern, Manu'a, and Western Districts, which are the three political divisions of American
Samoa.

 WNG710 has a sister station, WZ2529 at Mt. Olotele.

 Its transmitter is located at the opposite side of the island.
</item 1>

<item 2>
Rick Husband Amarillo International Airport
Rick Husband Amarillo International Airport (IATA: AMA, ICAO: KAMA, FAA LID: AMA) is a public airport six miles (10 km) east of downtown Amarillo, in Potter and
Randall Counties, Texas, United States.

 The airport was renamed in 2003 after NASA astronaut and Amarillo native Rick Husband, who died in the Space Shuttle "Columbia" disaster in February of that
year.
</item 2>

<item 3>
Albany International Airport
Albany International Airport (IATA: ALB, ICAO: KALB, FAA LID: ALB) is a public airport seven miles (11 km) northwest of Albany, in Albany County, New York,
United States.

 It is owned by the Albany County Airport Authority.
</item 3>

<item 4>
Tafuna, American Samoa
Tafuna' is a village on the east coast of Tutuila Island, American Samoa.

 It is located on a peninsula a mile north of Pago Pago International Airport and one mile south of Nu'uuli, American Samoa.
</item 4>

<item 5>
Pago Pago
Pago Pago ( ; Samoan: ] ) is the territorial capital of American Samoa.

 It is on the main island of American Samoa, Tutuila.

 The territory is served by Pago Pago International Airport at Tafuna, some 8 miles south west of Pago Pago.

 Tourism, entertainment, food, and tuna canning are its main industries.
</item 5>

<item 6>
Pago Pago International Airport
Pago Pago International Airport (IATA: PPG, ICAO: NSTU, FAA LID: PPG) , also known as Tafuna Airport, is a public airport located 7 miles (11.3 km) southwest of
the central business district of Pago Pago, in the village and plains of Tafuna on the island of Tutuila in American Samoa, an unincorporated territory of the
United States.
</item 6>

<item 7>
Susquehanna Area Regional Airport Authority
The Susquehanna Area Regional Airport Authority (SARAA) is the governing authority of Harrisburg International Airport, Capital City Airport, Franklin County
Regional Airport and Gettysburg Regional Airport in south-central Pennsylvania.

 SARAA was incorporated on September 9, 1997, and officially took over control of HIA and CXY airports from the Commonwealth of Pennsylvania on January 1, 1998.
</item 7>

<item 8>
Tutuila
Tutuila is the largest and the main island of American Samoa in the archipelago of Samoan Islands.

 It is the third largest island in the Samoan Islands chain of the Central Pacific located roughly 4000 km northeast of Brisbane, Australia and over 1200 km
northeast of Fiji.

 It contains a large, natural harbor, Pago Pago Harbor, where Pago Pago, the capital of American Samoa is situated.

 Pago Pago International Airport is also located on Tutuila island.

 Its land expanse is about 68% of the total land area of American Samoa and with 56,000 people accounts for 95% of its population.

 The island has six terrestrial and three marine ecosystems.
</item 8>

<item 9>
Inter Island Airways
Inter Island Airways (also known as "Inter Island Air") is a South Pacific regional airline based in Pago Pago, American Samoa.

 Inter Island Airways operates passenger and cargo flights in and between American Samoa, Independent Samoa and to neighboring Pacific island countries.

 Its main base of operations is at Pago Pago International Airport.
</item 9>

<item 10>
Pan Am Flight 806
Pan Am Flight 806 was an international scheduled flight from Auckland, New Zealand, to Los Angeles, California, with intermediate stops at Pago Pago, American
Samoa and Honolulu, Hawaii.

 On January 30, 1974, the Boeing 707 "Clipper Radiant" crashed on approach to Pago Pago International Airport, killing 87 passengers and ten crew members.
</item 10>

<item 11>
Lea County Regional Airport
Lea County Regional Airport (IATA: HOB, ICAO: KHOB) (Lea County-Hobbs Airport) is four miles (6.4 km) west of Hobbs, in Lea County, New Mexico.

 The airport covers 898 acre and has three runways.

 It is an FAA certified commercial airport served by United Airlines' affiliate with daily regional flights.

 Lea County Regional Airport is the largest of the three airports owned and operated by Lea County Government.

 Lea County also owns and operated two general aviation airports in Lovington and Jal, New Mexico.
</item 11>

<item 12>
Hoonah Airport
Hoonah Airport (IATA: HNH, ICAO: PAOH, FAA LID: HNH) is a state-owned public-use airport located one nautical mile (2 km) southeast of the central business
district of Hoonah, Alaska.
</item 12>

<item 13>
RAAF Base Amberley
Amberley was one of only two airfields in Australia (the other being Darwin International Airport) that were listed as a Transoceanic Abort (TOA) landing site
for the Space Shuttle.

 Amberley is currently undergoing a A$64 million dollar re-development program.

 The RAAF has plans to have Amberley operating as its "superbase" with flights of F/A-18F Super Hornets, F-35 Lightning II, KC-30A, C-17 Globemaster.

 No. 35 Squadron (Operating C-27J Spartan) is planned to move to the base from RAAF Base Richmond after it is fully equipped with the C-27J.
</item 13>

<item 14>
Pagano Nunatak
Pagano Nunatak ( ) is a notable rock nunatak with a pointed summit (1,830 m) which stands in relative isolation, 8 nautical miles (15 km) east of Hart Hills and
80 nautical miles (150 km) north-northeast of Ford Massif, Thiel Mountains.

 The nunatak was examined and sketched by Edward Thiel in the course of an airlifted seismic traverse along meridian 88W in the 1959-60 season.

 Named by Advisory Committee on Antarctic Names (US-ACAN) after Chief Warrant Officer Gerald Pagano (d.1981), USA, assistant for plans and operations on the
staff of the Commander, U.S. Naval Support Force, Antarctica, 1960–65; staff member, Center for Polar Archives, National Archives, 1972-81.
</item 14>

<item 15>
Veterans Memorial Stadium (Pago Pago)
Veterans Memorial Stadium is a football stadium located in Pago Pago Park, in Pago Pago, American Samoa.

 The 10,000 capacity venue is one of the smallest stadiums in Oceania, and serves as American Samoa's national stadium.

 It is the home venue of the American Samoa national football team, hosting all of their home games.

 It is currently used mostly for matches in various football codes, such as soccer, rugby league, and the territory's most popular code, American football.
</item 15>

<item 16>
Battle of Attu
The Battle of Attu, which took place from 11–30 May 1943, was a battle fought between forces of the United States, aided by Canadian reconnaissance and
fighter-bomber support, and the Empire of Japan on Attu Island off the coast of the Territory of Alaska as part of the Aleutian Islands Campaign during the
American Theater and the Pacific Theater and was the only land battle of World War II fought on incorporated territory of the United States.

 It is also the only land battle in which Japanese and American forces fought in Arctic conditions.
</item 16>

<item 17>
Yakutat Airport
Yakutat Airport (IATA: YAK, ICAO: PAYA, FAA LID: YAK) is a state owned, public use airport located three nautical miles (6 km) southeast of the central business
district of Yakutat, a city and borough in the U.S. state of Alaska which has no road access to the outside world.

 Airline service is subsidized by the Essential Air Service program.
</item 17>

<item 18>
Nu'uuli, American Samoa
Nu'uuli is a village on the central east coast of Tutuila Island, American Samoa.

 It is located on a peninsula several miles up from Pago Pago International Airport.
</item 18>

<item 19>
Jekyll Island Airport
Jekyll Island Airport is a small general aviation airport located in Jekyll Island, GA.

 It is around 2 miles away from central Jekyll Island, GA.

 Due to its small runway size and the nearby Brunswick Golden Isles Airport, no commercial airlines fly there, but scenic tours of the island fly from there.

 The airport has 3 based aircraft, and around 74 aircraft operations a day.
</item 19>

<item 20>
Pensacola International Airport
Pensacola International Airport (IATA: PNS, ICAO: KPNS, FAA LID: PNS) , formerly Pensacola Gulf Coast Regional Airport and Pensacola Regional Airport (Hagler
Field), is a public use airport three nautical miles (6 km) northeast of the central business district of Pensacola, in Escambia County, Florida, United States.

 It is owned by the City of Pensacola.

 Despite the name, this airport does not offer direct international flights.

 This airport is one of the five major airports in North Florida, others being: Northwest Florida Beaches International Airport, Destin-Fort Walton Beach
Airport Tallahassee International Airport, and Jacksonville International Airport.
</item 20>
=== END ITEM id=e1bd37b074e530a6 ===
