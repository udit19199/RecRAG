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

=== ITEM id=5fdfcb98a70049d9 ===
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
4197 ; 113th Congress ) , a bill that gives authority to federal employees who want to appeal their judgment to any federal court , and which allows
whistleblowers to appeal to any U.S. Court of Appeals that has jurisdiction . The bill would extend from three years after the effective date of the
Whistleblower Protection Enhancement Act of 2012 ( i.e. , December 27 , 2012 ) , the period allowed for : ( 1 ) filing a petition for judicial review of Merit
Systems Protection Board decisions in whistleblower cases , and ( 2 ) any review of such a decision by the Director of the Office of Personnel Management ( OPM
) . There is also a bill in its early stages called the FBI Whistleblower Protection Enhancement Act . This bill was introduced by Senators Grassley and Leahy
in 2015 . It would protect whistleblowers in the FBI more completely from reprisals by supervisors , by assigning administrative law judges to adjudicate the
cases , and enabling FBI employees to appeal their decisions to the courts . This bill is still in the process of possibly getting passed and has individuals
cosponsoring it in March 2016 .
</item 1>

<item 2>
Whistleblower Protection Act
Washington Post 2 Feb 2016 . Jump up ^ Grassley - Leahy Bill Improves Disclosure & Review Process for FBI Whistleblowers . Website of Senator Grassley . Dec 10
, 2015 External links ( edit ) `` Whistleblower Protection Act Information . '' U.S. Securities and Exchange Commission . January 30 , 2004 . Retrieved May 3 ,
2007 OSC Form 11 for filing a whistleblower retaliation complaint . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Whistleblower_Protection_Act&oldid=838141336 '' Categories : 1989 in law 101st United States Congress United States
federal criminal legislation Whistleblower protection legislation United States federal labor legislation Hidden categories : Wikipedia articles in need of
updating from January 2017 All Wikipedia articles in need of updating All articles with vague or ambiguous time Vague or ambiguous time from January 2017 Pages
using div col without cols and colwidth parameters Talk Contents About Wikipedia Add links This page was last edited on 25 April 2018 , at 05 : 17 . About
Wikipedia
</item 2>

<item 3>
Whistleblower Protection Act
November 7 , 2014 . Retrieved April 27 , 2016 . Jump up ^ https://obamawhitehouse.archives.gov/sites/default/files/image/ppd-19.pdf Jump up ^ WHISTLEBLOWER
PROTECTION ENHANCEMENT ACT OF 2012 REPORT OF THE COMMITTEE ON HOMELAND SECURITY AND GOVERNMENTAL AFFAIRS , UNITED STATES SENATE TO ACCOMPANY S. 743 . April 19 ,
2012 Jump up ^ https://www.gpo.gov/fdsys/pkg/CRPT-112srpt155/pdf/CRPT-112srpt155.pdf Jump up ^ `` H.R. 4197 - Summary '' . United States Congress . Retrieved
July 15 , 2014 . Jump up ^ `` H.R. 4197 - All Actions '' . United States Congress . Retrieved July 15 , 2014 . Jump up ^ Joe Davidson . How FBI blocks
whistleblower fighting dismissal ; new bill could help others . Washington Post 2 Feb 2016 .
</item 3>

<item 4>
Federalism
The federalists , on the other hand , argued that it was impossible to list all the rights , and those that were not listed could be easily overlooked because
they were not in the official bill of rights . Rather , rights in specific cases were to be decided by the judicial system of courts . After the American Civil
War , the federal government increased greatly in influence on everyday life and in size relative to the state governments . Reasons included the need to
regulate businesses and industries that span state borders , attempts to secure civil rights , and the provision of social services . The federal government
acquired no substantial new powers until the acceptance by the Supreme Court of the Sherman Anti-Trust Act . From 1938 until 1995 , the U.S. Supreme Court did
not invalidate any federal statute as exceeding Congress ' power under the Commerce Clause . Most actions by the federal government can find some legal support
among the express powers , such as the Commerce Clause , whose applicability has been narrowed by the Supreme Court in recent years .
</item 4>

<item 5>
Sentencing Reform Act
Sentencing Reform Act - Wikipedia Sentencing Reform Act Jump to : navigation , search The Sentencing Reform Act , part of the Comprehensive Crime Control Act of
1984 , was a U.S. federal statute intended to increase consistency in United States federal sentencing . It established the United States Sentencing Commission
. It also abolished federal parole , except for persons convicted under federal law before November 1 , 1987 , persons convicted under District of Columbia law
, `` transfer treaty '' inmates , persons who violated military law who are in federal civilian prisons , and persons who are defendants in state cases and who
are under the U.S. Marshals Service Witness Protection Program . The act was passed by large majorities in both houses of Congress . References ( edit ) Jump up
^ `` An Overview of the United States Sentencing Commission '' ( PDF ) . United States Sentencing Commission . United States Sentencing Commission . Retrieved 9
August 2011 . Jump up ^ Barry L. Johnson . `` Sentencing Reform Act ( 1984 ) '' . eNotes . Retrieved 9 August 2011 .
</item 5>

<item 6>
List of United States federal legislation
This numbering is continuous across sessions of Congress and does not include acts relating to individuals , which are analogously given Private Law X-Y
designations . ( From 1901 to 1957 , the Statutes at Large listed both a chapter and a Public / Private number for each act ) See examples below. There are many
laws . Examples ( edit ) The Militia Act of 1862 of July 17 , 1862 , Sess. 2 , ch. 201 , was the 201st Act of the second session of the 37th Congress . The
National Banking Act of February 25 , 1863 , Sess. 3 , ch. 58 , was the 58th Act of the third session of the 37th Congress . The Global Anti-Semitism Review Act
of 2004 of October 16 , 2004 , Pub. L. 108 -- 332 , 118 Stat. 1282 , was the 332nd Act of Congress ( statute ) passed in the 108th Congress . It can be found in
volume 118 of the U.S. Statutes at Large , starting at page 1282 .
</item 6>

<item 7>
President of the United States
While not enshrined in the Constitution , or any other law , Washington 's action created the precedent for the privilege . When Richard Nixon tried to use
executive privilege as a reason for not turning over subpoenaed evidence to Congress during the Watergate scandal , the Supreme Court ruled in United States v.
Nixon , 418 U.S. 683 ( 1974 ) , that executive privilege did not apply in cases where a president was attempting to avoid criminal prosecution . When President
Bill Clinton attempted to use executive privilege regarding the Lewinsky scandal , the Supreme Court ruled in Clinton v. Jones , 520 U.S. 681 ( 1997 ) , that
the privilege also could not be used in civil suits . These cases established the legal precedent that executive privilege is valid , although the exact extent
of the privilege has yet to be clearly defined . Additionally , federal courts have allowed this privilege to radiate outward and protect other executive branch
employees , but have weakened that protection for those executive branch communications that do not involve the president . President George W. Bush delivers
the 2007 State of the Union Address , with Vice President Dick Cheney and Speaker of the House Nancy Pelosi .
</item 7>

<item 8>
List of United States federal legislation
However , most executive branch and Judicial Branch regulations must originate in a congressional grant of power . See also : Executive orders of the President
; regulations of Executive branch departments and administrative agencies ; and the procedural rules of the federal courts . Contents ( hide ) 1 Publication of
the law 1.1 Statutes at Large ( Stat . ) 1.2 Sessions ( Sess . ) and Chapters ( ch . ) 1.3 Public laws 1.4 Examples 2 Congress of the Confederation 3 United
States Congress 3.1 1789 to 1901 : 1st through 56th Congresses 3.2 1901 to 2001 : 57th through 106th Congresses 3.3 2001 to present : 107th and subsequent
Congresses 4 See also 5 Sources 6 References Publication of the law ( edit ) Statutes at Large ( Stat. . ) ( edit ) Acts of Congress are published in the United
States Statutes at Large .
</item 8>

<item 9>
Whistleblower Protection Act
See also ( edit ) Whistleblower protection in United States False Claims Act Federal crime Immunity from prosecution Informant List of whistleblowers Qui tam
Testimony Turn state 's evidence White collar crime Witness Witness intimidation United States Federal Witness Protection Program United States Marshals Service
References ( edit ) Jump up ^ Public Law 101 - 12 ( 1989 ) at gpo.gov Jump up ^ Peter Eisler ( 2010 - 03 - 15 ) . `` Whistleblowers '' . USA TODAY . Jump up ^
High Court Trims Whistleblower Rights Jump up ^ McCarthy , Robert J. `` Blowing in the Wind : Answers for Federal Whistleblowers '' . William & Mary Policy
Review 3 : 184 ( 2012 ) . Jump up ^ `` Know Your Rights FAQ '' . National Whistleblowers Center . Retrieved April 27 , 2016 . Jump up ^ `` Whistleblower
protection case reaches US Supreme Court '' . Courage Foundation . November 7 , 2014 . Retrieved April 27 , 2016 .
</item 9>

<item 10>
Federalism
- J. Proudhon , The Principle of Federation , 1863 . A Comparative Bibliography : Regulatory Competition on Corporate Law A Rhetoric for Ratification : The
Argument of the Federalist and its Impact on Constitutional Interpretation Brainstorming National ( in French ) Teaching about Federalism in the United States -
From the Education Resources Information Center Clearinghouse for Social Studies / Social Science Education Bloomington , Indiana . An Ottawa , Ontario , Canada
- based international organization for federal countries that share best practices among countries with that system of government Tenth Amendment Center
Federalism and States Rights in the U.S. BackStory Radio episode on the origins and current status of Federalism Constitutional law scholar Hester Lessard
discusses Vancouver 's Downtown Eastside and jurisdictional justice McGill University ,
</item 10>

<item 11>
Whistleblower Protection Act
The most common characteristics for a court claim that are encompassed within the protection of the Act include : that the plaintiff is an employee or person
covered under the specific statutory or common law relied upon for action , that the defendant is an employer or person covered under the specific statutory or
common law relied upon for the action , that the plaintiff engaged in protected whistleblower activity , that the defendant knew or had knowledge that the
plaintiff engaged in such activity , that there was retaliatory action taken against the one doing the whistleblowing and that the unfair treatment would not
have occurred if the plaintiff had n't brought to attention the activities . Robert MacLean blew the whistle on the fact that the TSA had cut its funding for
more air marshals . In 2009 MacLean , represented by the Government Accountability Project , challenged his dismissal at the Merit Systems Protection Board , on
the grounds that `` his disclosure of the text message was protected under the Whistleblower Protection Act of 1989 , because he ' reasonably believe ( d ) '
that the leaked information disclosed ' a substantial and specific danger to public health or safety ' . ''
</item 11>

<item 12>
President of the United States
The state secrets privilege allows the president and the executive branch to withhold information or documents from discovery in legal proceedings if such
release would harm national security . Precedent for the privilege arose early in the 19th century when Thomas Jefferson refused to release military documents
in the treason trial of Aaron Burr and again in Totten v. United States 92 U.S. 105 ( 1876 ) , when the Supreme Court dismissed a case brought by a former Union
spy . However , the privilege was not formally recognized by the U.S. Supreme Court until United States v. Reynolds 345 U.S. 1 ( 1953 ) , where it was held to
be a common law evidentiary privilege . Before the September 11 attacks , use of the privilege had been rare , but increasing in frequency . Since 2001 , the
government has asserted the privilege in more cases and at earlier stages of the litigation , thus in some instances causing dismissal of the suits before
reaching the merits of the claims , as in the Ninth Circuit 's ruling in Mohamed v. Jeppesen Dataplan , Inc .
</item 12>

<item 13>
Whistleblower Protection Act
Obama appointed a new chairperson and vice chairperson with backgrounds as federal worker advocates , but Tom Devine of GAP says , `` It 's likely to take years
for them to turn things around . '' Currently , this office works to protect the Merit System Principles and promote an effective Federal workforce free of
Prohibited Personnel Practices . The Court of Appeals for the Federal Circuit was established under Article III of the Constitution on October 1 , 1982 . It is
the only court empowered to hear appeals of whistleblower cases decided by the merit board , has been criticized by Senator Grassley ( R - Iowa ) and others in
Congress for misinterpreting whistleblower laws and setting a precedent that is hostile to claimants . Between 1994 and 2010 , the court had ruled for
whistleblowers in only three of 203 cases decided on their merits , GAP 's analysis found . Legal cases ( edit ) The U.S.
</item 13>

<item 14>
Whistleblower Protection Act
Legal cases ( edit ) The U.S. Supreme Court , in the case of Garcetti v. Ceballos , 04 - 473 , ruled in 2006 that government employees do not have protection
from retaliation by their employers under the First Amendment of the Constitution when they speak pursuant to their official job duties . The U.S. Merit Systems
Protection Board ( MSPB ) uses agency lawyers in the place of administrative law judges to decide federal employees ' whistleblower appeals . These lawyers ,
dubbed `` attorney examiners , '' deny 98 % of whistleblower appeals ; the Board and the Federal Circuit Court of Appeals give great deference to their initial
decisions , resulting in affirmance rates of 97 % and 98 % , respectively .
</item 14>

<item 15>
Whistleblower Protection Act
Whistleblower Protection Act - Wikipedia Whistleblower Protection Act Jump to : navigation , search For the Act in India , see Whistle Blowers Protection Act ,
2011 . Whistleblower Protection Act Long title An Act to amend title 5 , United States Code , to strengthen the protections available to Federal employees
against prohibited personnel practices , and for other purposes . Nicknames Whistleblower Protection Act of 1989 Enacted by the 101st United States Congress
Effective April 10 , 1989 Citations Public law 101 - 12 Statutes at Large 103 Stat. 16 Codification Titles amended 5 U.S.C. : Government Organization and
Employees U.S.C. sections amended 5 U.S.C. ch. 12 § 1201 et seq . Legislative history Introduced in the Senate as S.
</item 15>

<item 16>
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
</item 16>

<item 17>
Whistleblower Protection Act
Legislative history Introduced in the Senate as S. 20 by Carl Levin ( D -- MI ) on January 25 , 1989 Passed the Senate on March 16 , 1989 ( 97 - 0 , Roll call
vote 24 , via Senate.gov ) Passed the House on March 21 , 1989 ( Agreed voice vote ) Signed into law by President George H.W. Bush on April 10 , 1989 The
Whistleblower Protection Act of 1989 , Pub. L. 101 - 12 as amended , is a United States federal law that protects federal whistleblowers who work for the
government and report agency misconduct . A federal agency violates the Whistleblower Protection Act if agency authorities take ( or threaten to take )
retaliatory personnel action against any employee or applicant because of disclosure of information by that employee or applicant . Whistleblowers may file
complaints that they believe reasonably evidences a violation of a law , rule or regulation ; gross mismanagement ; gross waste of funds ; an abuse of authority
; or a substantial and specific danger to public health or safety .
</item 17>

<item 18>
Whistleblower Protection Act
Specifically , the Federal Circuit has wrongly accorded a narrow definition to the type of disclosure that qualifies for whistleblower protection . Additionally
, the lack of remedies under current law for most whistleblowers in the intelligence community and for whistleblowers who face retaliation in the form of
withdrawal of the employee 's security clearance leaves unprotected those who are in a position to disclose wrongdoing that directly affects our national
security . '' S. 743 would address these problems by restoring the original congressional intent of the WPA to adequately protect whistleblowers , by
strengthening the WPA , and by creating new whistleblower protections for intelligence employees and new protections for employees whose security clearance is
withdrawn in retaliation for having made legitimate whistleblower disclosures . S. 743 ultimately became Pub. L. 112 - 199 ( S. Rep. 112 - 155 ) . Related
legislation ( edit ) This section needs to be updated . Please update this article to reflect recent events or newly available information . ( January 2017 ) On
July 14 , 2014 , the United States House of Representatives voted to pass the All Circuit Review Extension Act ( H.R.
</item 18>

<item 19>
Whistleblower Protection Act
MacLean won the case in a ruling of 7 -- 2 in the Supreme Court in January 2015 . Whistleblower Protection Enhancement Act and Presidential Policy Directive 19
( edit ) President Barack Obama issued Presidential Policy Directive 19 ( PPD - 19 ) , entitled `` Protecting Whistleblowers with Access to Classified
Information '' . According to the law signed by Obama on October 10 , 2012 , it is written that `` this Presidential Policy Directive ensures that employees ( 1
) serving in the Intelligence Community or ( 2 ) who are eligible for access to classified information can effectively report waste , fraud , and abuse while
protecting classified national security information . It prohibits retaliation against employees for reporting waste , fraud , and abuse . However , according
to a report that the Committee on Homeland Security and Governmental Affairs submitted to accompany S. 743 , `` the federal whistleblowers have seen their
protections diminish in recent years , largely as a result of a series of decisions by the United States Court of Appeals for the Federal Circuit , which has
exclusive jurisdiction over many cases brought under the Whistleblower Protection Act ( WPA ) .
</item 19>

<item 20>
Women's Health Initiative
In 1986 , the NIH issued recommendations that women be included in all research studies . To further promote the study of women , in 1990 , the NIH created the
Office of Research on Women 's Health . In 1990 , however , a report was published by the General Accounting Office ( GAO ) , at the request of the
Congressional Caucus on Women 's Issues , which stated that this NIH policy was not being adequately applied to research grant applications . As a consequence ,
beginning in 1991 , NIH strengthened the policy to require , rather than recommend , the inclusion of women in clinical research ( when appropriate ) in order
to obtain funding . It was these changes in societal attitudes and policy toward women 's health research , in addition to the demonstration that such a large
study was not only feasible , but could be done economically , that gave rise to the WHI . WHI study antecedents and demonstration of feasibility for a large -
scale intervention study ( edit ) Among postmenopausal women , cardiovascular disease , cancer , and osteoporosis are the leading causes of morbidity and
mortality , as well as impaired quality of life .
</item 20>
=== END ITEM id=5fdfcb98a70049d9 ===

=== ITEM id=f0dd2ca4bedc3783 ===
Gold sentences and facts:
Sentence 0: St. Elizabeths Hospital opened in 1855 as the first federally operated psychiatric hospital in the United States.
  Fact 0.0: St. Elizabeths Hospital opened in 1855.
  Fact 0.1: St. Elizabeths Hospital opened as the first federally operated psychiatric hospital in the United States.
Sentence 1:  Founded in 1861, it is the longest continuously operating hospital in the District.
  Fact 1.0: St. Elizabeths Hospital was founded in 1861.
  Fact 1.1: St. Elizabeths Hospital is the longest continuously operating hospital in the District.

Retrieved items:
<item 1>
St. John's Regional Medical Center (California)
St. John's Regional Medical Center is a hospital located in Oxnard, California in the United States, and is operated by Dignity Health, along with its sister
hospital, St. John's Pleasant Valley Hospital in Camarillo, California.

 The hospital was founded in 1912.

 St. John's Regional Medical Center and St. John's Pleasant Valley Hospital offer comprehensive medical services, including 24-hour emergency medical and
surgical services and care, cancer and oncology care and support, cardiovascular care, community outreach and screenings, diagnostic imaging services,
laboratory services, maternity and women's services, neonatal intensive care, palliative care, patient and family education, rehabilitation services, spine and
orthopedic care, weight loss surgery, wound healing and oxygen therapy, and more.

 Together, St. John's Regional Medical Center and St. John's Pleasant Valley Hospital represent the largest acute-care health organization in Ventura County.

 St. John's hospitals serve all of Ventura County and beyond, including the cities of Camarillo, Moorpark, Oxnard, Port Hueneme, Ventura, and Somis.
</item 1>

<item 2>
Winfred Overholser
Winfred Overholser (1892 – October 6, 1964) was an American psychiatrist, president of the American Psychiatric Association, and for 25 years the superintendent
of St. Elizabeths Hospital, a federal institution for the mentally ill in Washington, D.C.
</item 2>

<item 3>
Elizabeth City Regional Airport
Elizabeth City Regional Airport (IATA: ECG, ICAO: KECG, FAA LID: ECG) is a joint civil-military public and military use airport located three nautical miles
(6 km) southeast of the central business district of Elizabeth City, in Pasquotank County, North Carolina, United States.

 The airport, on the shore of the Pasquotank River, is also known as Elizabeth City-Pasquotank County Regional Airport or ECG Regional Airport.

 It is included in the National Plan of Integrated Airport Systems for 2011–2015, which categorized it as a "general aviation" facility.
</item 3>

<item 4>
Ware's Department Store
from 1899 to 1916, and an active member of St. John’s Methodist Episcopal Church.

 He retired from his active business in 1932.
</item 4>

<item 5>
Vassar Brothers Medical Center
Vassar Brother Medical Center (locally known as Vassar Hospital or VBMC) is a major medical facility located in the city of Poughkeepsie, New York that is a
member of the Health Quest network, a nonprofit family of hospitals and healthcare centers in the Hudson Valley area.

 VBMC is one of two major medical centers located in Dutchess County, New York, the other being Mid-Hudson Regional Hospital of Westchester Medical Center.

 The hospital was first incorporated in 1882 under the name Vassar Brothers Hospital, following contributions made by John Guy Vassar following the death of his
brother.

 The hospital opened its doors in 1887, and initially had 40 beds divided up into four wards, each containing ten beds.

 At the time the hospital opened it also contained a labor and delivery ward, a children's ward, a nursery, three private rooms, and two isolation rooms.

 Several major renovations occurred in 1983, 1991, and 2001; adding critical care areas, a new operating and delivery wing, and a cancer care center,
respectively.
</item 5>

<item 6>
Westminster St Margaret and St John
St Margaret was an ancient parish in the City and Liberty of Westminster and the county of Middlesex.

 It included the core of modern Westminster, including the Palace of Westminster and the area around, but not including Westminster Abbey.

 In 1727 it was divided into St Margaret's and St John's, to coincide with the building of the Church of St John the Evangelist, constructed by the Commission
for Building Fifty New Churches in Smith Square to meet the demands of the growing population, but there continued to be a single vestry for the parishes of St
Margaret and St John.

 This was reformed in 1855 by the Metropolis Management Act, and the two parishes formed the Westminster District until 1887.

 In 1889 St Margaret and St John became part of the County of London.

 The vestry was abolished in 1900, to be replaced by Westminster City Council, but St Margaret and St John continued to have a nominal existence until 1922.
</item 6>

<item 7>
Providence Hospital (Washington, D.C.)
Providence Hospital is a 408 bed hospital located in the District of Columbia.

 Founded in 1861, it is the longest continuously operating hospital in the District.

 Providence Hospital is a member of Ascension Health, the largest non-profit health care organization in the United States.
</item 7>

<item 8>
History of psychiatric hospitals in Pittsburgh
Pittsburgh, Pennsylvania, United States, is home to a plethora of hospitals, be it for the physically ill or, what was defined as the insane and feeble minded.

 In 1891, the St. Margaret Memorial Hospital opened under John H. Shoenberger.

 In 1908, the Pittsburgh Hospital was run under C. A. Fagan, and on June 1, 1889, the South Side Hospital opened under Anna M. Rindlaub.

 Pittsburgh, commonly known as the "Steel City," also built up a reputation for its abundance of hospitals that had opened up within a fairly close time period
of each other.

 During this time, many new mental hospitals were established due to overcrowding.

 In 1899, a building to house the mentally insane, Mayview State Hospital, was constructed; but it was not long before the complex had a reputation “as a place
of sorrow” due to the lack of proper health care patients received during their stay.
</item 8>

<item 9>
Queen Elizabeth-class aircraft carrier
The "Queen Elizabeth" class is a class of two aircraft carriers of the United Kingdom's Royal Navy.

 The first,  , was named on 4 July 2014, with her ship commissioning planned for 2017, and an initial operating capability expected in 2018.

 The second, HMS "Prince of Wales" , is scheduled to be launched around Summer 2017, followed by commissioning in 2020 and service thereafter.

 On 5 September 2014, at the NATO 2014 Wales summit, the Prime Minister David Cameron announced that the second carrier would be brought into service, ending
years of uncertainty surrounding its future.

 This was confirmed by the November 2015 Government Strategic Defence Review, with both carriers entering service, one being available at any time.
</item 9>

<item 10>
Graph query row:
hospital: St. Elizabeths Hospital
date: 1855
relationship: None
</item 10>

<item 11>
Vassar Brothers Medical Center
In 2002 Vassar Brothers Hospital officially became Vassar Brothers Medical Center.

 In September 2016, VBMC announced a new $500 million expansion which would almost double the number of available rooms.

 Construction on the expansion is expected to be completed in 2019.
</item 11>

<item 12>
Arnold Mills Historic District
Arnold Mills Historic District is a historic district encompassing a modest 19th-century mill village in eastern Cumberland, Rhode Island.

 The district lies along the Nate Whipple Highway (Rhode Island Route 120) and Sneech Pond Road, south of the Arnold Mills Reservoir.

 Sneech Pond Road was formerly the major east-west highway through the area prior to the construction of the Nate Whipple Highway in the 1960s.

 The Arnold Mills village is in part bisected by Abbott Run, the stream which serves as the outlet of the reservoir; Sneech Pond Road crosses the run on an
early 20th-century steel Pratt pony truss, now closed to vehicular traffic.

 The houses along this road generally date from the late 18th to mid-19th century, and mainly reflect Federal and Greek Revival styling.

 The most prominent structure in the district is the Arnold Mills United Methodist Church, located at the western end of the district on Nate Whipple Highway;
it was built 1825-27 and remodeled in 1846.
</item 12>

<item 13>
Old Church of St George, Hill Street Dublin
The Old Church of St. George, commonly called "Little George's" in Hill Street (formerly Temple Street Lower) Parish of St. Mary, Dublin was built in 1668 by
the Eccles family for their workmen and also as a chapel-of-ease to the nearby St. Mary's Church.

 However, that St. Mary's Church was not St. Mary's Church, Dublin as its foundation stone was laid in 1700, and it was not St. Mary's Abbey, Dublin as it was
dissolved in 1539.

 Therefore St George's church, Hill Street, may have been a Chapel-of-Ease to St. Michan's Church in Church Street.

 The main body of the church, with the exception of the tower, was demolished in 1894.
</item 13>

<item 14>
St. Elizabeths Hospital
St. Elizabeths Hospital opened in 1855 as the first federally operated psychiatric hospital in the United States.

 Housing over 8,000 patients at its peak in the 1950s, the hospital at one point had a fully functioning medical-surgical unit, a school of nursing, and
accredited internships and psychiatric residencies.

 Its campus was designated a National Historic Landmark in 1990.
</item 14>

<item 15>
Douglass (Washington, D.C.)
Douglass is a residential neighborhood in Southeast Washington, D.C., on the eastern side of St. Elizabeths Hospital, on the border of the Congress Heights
Metro Station.

 It is bounded by Suitland Parkway to the north and east, Alabama Avenue to the south, and the St. Elizabeths campus to the west.
</item 15>

<item 16>
St Mary de Lode Church, Gloucester
St Mary de Lode Church, Archdeacon Street, Gloucester GL1 2QT, is a Church of England church immediately outside the grounds of Gloucester Cathedral.

 It is believed by some to be on the site of the first Christian church in Britain.

 The church is in the Diocese of Gloucester and Grade I listed by English Heritage.

 It has also been known as "St. Mary Before the Gate of St. Peter", "St. Mary Broad Gate" and "St. Mary De Port".
</item 16>

<item 17>
Heritage Hospital
Heritage Hospital is a hospital located in Tarboro, North Carolina.

 It is a part of the University Health Systems of Eastern Carolina (UHSEC).

 Edgecombe General Hospital opened as a county-owned hospital in 1916.

 It succeeded Pittman Hospital, which opened in 1901.

 In 1959, the Hill-Burton Act helped combine Edgecombe General Hospital, with three other facilities.

 Edgecombe County sold the hospital to Hospital Corporation of America (HCA) in 1982.

 HCA opened a 127-bed facility in 1985, named Heritage Hospital.

 UHSEC bought Heritage Hospital in 1998 from HCA.

 The hospitals focus is as a community hospital.

 The hospital has 101 general and 16 rehabilitation hospital beds.

 It has five Shared Inpatient/Ambulatory Surgery, two Endoscopy, and one C-Section operating rooms.
</item 17>

<item 18>
Graph query row:
hospital: Providence Hospital
date: 1861
relationship: None
</item 18>

<item 19>
Province of New Jersey
The Province of New Jersey was one of the Middle Colonies of Colonial America and became the U.S. state of New Jersey in 1776.

 The province had originally been settled by Europeans as part of New Netherland, but came under English rule after the surrender of Fort Amsterdam in 1664,
becoming a proprietary colony.

 The English then renamed the province after the Isle of Jersey in the English Channel.

 The Dutch Republic reasserted control for a brief period in 1673–1674.

 After that it consisted of two political divisions, East Jersey and West Jersey, until they were united as a royal colony in 1702.

 The original boundaries of the province were slightly larger than the current state, extending into a part of the present state of New York, until the border
was finalized in 1773.
</item 19>

<item 20>
Montefiore New Rochelle Hospital
Montefiore New Rochelle Hospital (formerly Sound Shore Medical Center) is a community-based, teaching hospital located at 16 Guion Place in the city of New
Rochelle, in Westchester County, New York, and affiliated with the Albert Einstein College of Medicine.

 The hospital opened in 1892 as New Rochelle Hospital.

 On November 6, 2013, Sound Shore was acquired by the Bronx-based Montefiore Medical Center, the University Hospital for the Albert Einstein College of
Medicine, was renamed Montefiore New Rochelle Hospital, and became part of the Montefiore Health System.
</item 20>
=== END ITEM id=f0dd2ca4bedc3783 ===

=== ITEM id=af1d415653930c8f ===
Gold sentences and facts:
Sentence 0: Much of the humus in most soils has persisted for more than 100 years , rather than having been decomposed into CO , and can be regarded as stable ; this organic matter has been protected from decomposition by microbial or enzyme action because it is hidden ( occluded ) inside small aggregates of soil particles , or tightly sorbed or complexed ) to clays . Most humus that is not protected in this way is decomposed within 10 years and can be regarded as less stable or more labile . Stable humus contributes few plant - available nutrients in soil , but it helps maintain its physical structure . A very stable form of humus is formed from the slow oxidation of soil carbon after the incorporation of finely powdered charcoal into the topsoil . This process is speculated to have been important in the formation of the very fertile Amazonian terra preta do Indio .
  Fact 0.0: Much of the humus in most soils has persisted for more than 100 years rather than having been decomposed into CO.
  Fact 0.1: The long-persisting humus in most soils can be regarded as stable.
  Fact 0.2: Much of the humus in most soils has been protected from decomposition by microbial or enzyme action.
  Fact 0.3: Protected humus is hidden (occluded) inside small aggregates of soil particles, or is tightly sorbed or complexed to clays.
  Fact 0.4: Most humus that is not protected in this way is decomposed within 10 years.
  Fact 0.5: Humus that is not protected in this way can be regarded as less stable or more labile.
  Fact 0.6: Stable humus contributes few plant-available nutrients in soil.
  Fact 0.7: Stable humus helps maintain the physical structure of soil.
  Fact 0.8: A very stable form of humus is formed from the slow oxidation of soil carbon after finely powdered charcoal is incorporated into the topsoil.
  Fact 0.9: The formation of the very stable humus from charcoal is speculated to have been important in the formation of the very fertile Amazonian terra preta do Indio.

Retrieved items:
<item 1>
Humus
, 2011 . Accessed 24 Nov 2011 . < http://www.britannica.com/EBchecked/topic/276408/humus > . Jump up ^ Chertov , O.G. ; Kornarov , A.S. ; Crocker , G. ; Grace ,
P. ; Klir , J. ; Körschens , M. ; Poulton , P.R. ; Richter , D. ( 1997 ) . `` Simulating trends of soil organic carbon in seven long - term experiments using
the SOMM model of the humus types '' . Geoderma. 81 : 121 -- 135 . doi : 10.1016 / S0016 - 7061 ( 97 ) 00085 - 2 . Jump up ^ Baritz , R. , 2003 . Humus forms in
forests of the northern German lowlands . Schweizerbart , Stuttgart , Germany , 145 pp. ( 2 ) Jump up ^ Bunting , B.T. ; Lundberg , J. ( 1995 ) .
</item 1>

<item 2>
Humus
Organic Geochemistry. 23 : 1023 -- 1028 . doi : 10.1016 / 0146 - 6380 ( 95 ) 00094 - 1 . Jump up ^ Muscoloa , A. ; Bovalob , F. ; Gionfriddob , F. ; Nardi , S.
( 1999 ) . `` Earthworm humic matter produces auxin - like effects on Daucus carota cell growth and nitrate metabolism '' . Soil Biology and Biochemistry . 31 :
1303 -- 1311 . doi : 10.1016 / S0038 - 0717 ( 99 ) 00049 - 8 . Jump up ^ Vermiculture Jump up ^ Dungait , J.A. ; Hopkins , D.W. ; Gregory , A.S. ; Whitmore ,
A.P. ( 2012 ) . `` Soil organic matter turnover is governed by accessibility not recalcitrance '' ( PDF ) . Global Change Biology . 18 ( 6 ) : 1781 -- 1796 .
doi : 10.1111 / j.
</item 2>

<item 3>
Humus
See also ( edit ) Biochar Biomass Biotic material Detritus Glomalin Humic acid Immobilization ( soil science ) Mineralization ( soil science ) Mycorrhizal fungi
and soil carbon storage Organic matter Plant litter Soil horizon Soil organic matter Soil science Terra preta References ( edit ) Jump up ^ `` Humus . ''
Dictionary.com Unabridged , version 1.1 . Random House , Inc. , 23 Sep 2008 , in ( 1 ) . Jump up ^ Whitehead , D.C. ; Tinsley , J. ( 1963 ) . `` The
biochemistry of humus formation '' . Journal of the Science of Food and Agriculture . 14 ( 12 ) : 849 -- 857 . doi : 10.1002 / jsfa. 2740141201 . Retrieved 26
July 2014 . Jump up ^ `` Humus . '' Encyclopaedia Britannica . Encyclopaedia Britannica Online . Encyclopaedia Britannica Inc. , 2011 . Accessed 24 Nov 2011 .
</item 3>

<item 4>
Humus
Soil Biology and Biochemistry . 26 ( 2 ) : 183 -- 220 . doi : 10.1016 / 0038 - 0717 ( 94 ) 90161 - 9 . Jump up ^ Humintech ® Definition Of Soil Organic Matter &
Humic Acids Based Products Jump up ^ Brady , N.C. ; Weil , R.R. ( 1999 ) . The nature and properties of soils . Upper Saddle River , N.J. : Prentice Hall , Inc
. Jump up ^ Soil biology Jump up ^ Berg , B. , McClaugherty , C. , 2007 . Plant litter : decomposition , humus formation , carbon sequestration , 2nd ed .
Springer , 338 pp. , ISBN 3 - 540 - 74922 - 5 Jump up ^ Levin , L. ; Forchiassin , F. ; Ramos , A.M. ( 2002 ) . `` Copper induction of lignin - modifying
enzymes in the white - rot fungus Trametes trogii '' . Mycologia. 94 : 377 -- 383 .
</item 4>

<item 5>
Humus
42 ( 13 ) : 4946 -- 4951 . Bibcode : 2008EnST ... 42.4946 H . doi : 10.1021 / es800072c . PMID 18678031 . External links ( edit ) Find more aboutHumusat
Wikipedia 's sister projects Definitions from Wiktionary Quotations from Wikiquote Jerzy Weber . `` Types of humus in soils '' . Agricultural University of
Wroclaw , Poland . Retrieved 2013 - 12 - 12 . Wershaw , R.L. `` Evaluation of conceptual models of natural organic matter ( humus ) from a consideration of the
chemical and biochemical processes of humification '' ( PDF ) . pubs.usgs.gov . USGS . Retrieved 14 March 2016 . IHSS . `` What are Humic Substances ? '' .
International Humic Substances Society . Retrieved 19 February 2018 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Humus&oldid=836895980 ''
Categories : Composting Soil improvers
</item 5>

<item 6>
Humus
( 2002 ) . `` Estimation of field capacity and moisture retention based on regression analysis involving chemical and physical properties in Alfisols and
Ultisols of the state of Rio de Janeiro '' . Communications in Soil Science and Plant Analysis . 33 ( 13 -- 14 ) : 2037 -- 2055 . doi : 10.1081 / CSS -
120005747 . Jump up ^ Hempfling , R. ; Schulten , H.R. ; Horn , R. ( 1990 ) . `` Relevance of humus composition to the physical / mechanical stability of
agricultural soils : a study by direct pyrolysis - mass spectrometry '' . Journal of Analytical and Applied Pyrolysis. 17 ( 3 ) : 275 -- 281 . doi : 10.1016 /
0165 - 2370 ( 90 ) 85016 - G . Jump up ^ Soil Development : Soil Properties Archived 28 November 2012 at the Wayback Machine . ^ Jump up to : Szalay , A ( 1964
) .
</item 6>

<item 7>
Humus
Plant remains , including those that animals digested and excreted , contain organic compounds : sugars , starches , proteins , carbohydrates , lignins , waxes
, resins , and organic acids . Decay in the soil begins with the decomposition of sugars and starches from carbohydrates , which decompose easily as
detritivores initially invade the dead plant organs , while the remaining cellulose and lignin decompose more slowly . Simple proteins , organic acids ,
starches , and sugars decompose rapidly , while crude proteins , fats , waxes , and resins remain relatively unchanged for longer periods of time . Lignin ,
which is quickly transformed by white - rot fungi , is one of the primary precursors of humus , together with by - products of microbial and animal activity .
The humus produced by humification is thus a mixture of compounds and complex biological chemicals of plant , animal , or microbial origin that has many
functions and benefits in soil . Some judge earthworm humus ( vermicompost ) to be the optimal organic manure .
</item 7>

<item 8>
Humus
Humus has many nutrients that improve the health of soil , nitrogen being the most important . The ratio of carbon to nitrogen ( C : N ) of humus is 10 : 1 .
Contents ( hide ) 1 Description 2 Humification 3 Stability 4 Horizons 5 Benefits of soil organic matter and humus 6 See also 7 References 8 External links
Description ( edit ) It is difficult to define humus precisely because it is a very complex substance which is not fully understood . Humus is different from
decomposing soil organic matter . The latter looks rough and has visible remains of the original plant or animal matter . Fully humified humus , on the contrary
, has a uniformly dark , spongy , and jelly - like appearance , and is amorphous ; it may gradually decompose over several years or persist for millennia . It
has no determinate shape , structure , or quality . However , when examined under a microscope , humus may reveal tiny plant , animal , or microbial remains
that have been mechanically , but not chemically , degraded . This suggests an ambiguous boundary between humus and soil organic matter .
</item 8>

<item 9>
Humus
Humus is a colloidal substance and increases the cation exchange capacity of soil , hence its ability to store nutrients by chelation . While these nutrient
cations are available to plants , they are held in the soil and prevented from being leached by rain or irrigation . Humus can hold the equivalent of 80 -- 90 %
of its weight in moisture , and therefore increases the soil 's capacity to withstand drought . The biochemical structure of humus enables it to moderate , i.e.
buffer , excessive acidic or alkaline soil conditions . During humification , microbes secrete sticky , gum - like mucilages ; these contribute to the crumby
structure ( tilth ) of the soil by adhering particles together and allowing greater aeration of the soil . Toxic substances such as heavy metals and excess
nutrients can be chelated , i.e. , bound to the organic molecules of humus , and so prevented from leaching away . The dark , usually brown or black , color of
humus helps to warm cold soils in Spring .
</item 9>

<item 10>
Humus
The process that converts soil organic matter into humus feeds the population of microorganisms and other creatures in the soil , and thus maintains high and
healthy levels of soil life . The rate at which soil organic matter is converted into humus promotes ( when fast ) or limits ( when slow ) the coexistence of
plants , animals , and microorganisms in the soil . Effective humus and stable humus are additional sources of nutrients for microbes : the former provides a
readily available supply and the latter acts as a longeval storage reservoir . Decomposition of dead plant material causes complex organic compounds to be
slowly oxidized ( lignin - like humus ) or to decompose into simpler forms ( sugars and amino sugars , and aliphatic and phenolic organic acids ) , which are
further transformed into microbial biomass ( microbial humus ) or reorganized , and further oxidized , into humic assemblages ( fulvic and humic acids ) , which
bind to clay minerals and metal hydroxides . The ability of plants to absorb humic substances with their roots and metabolize them has been long debated . There
is now a consensus that humus functions hormonally rather than simply nutritionally in plant physiology .
</item 10>

<item 11>
Humus
This suggests an ambiguous boundary between humus and soil organic matter . While distinct , humus is an integral part of soil organic matter . Humification (
edit ) Microorganisms decompose a large portion of the soil organic matter into inorganic minerals that the roots of plants can absorb as nutrients . This
process is termed `` mineralization '' . In this process , nitrogen ( nitrogen cycle ) and the other nutrients ( nutrient cycle ) in the decomposed organic
matter are recycled . Depending on the conditions in which the decomposition occurs , a fraction of the organic matter does not mineralize , and instead is
transformed by a process called `` humification '' into concatenations of organic polymers . Because these organic polymers are resistant to the action of
microorganisms , they are stable , and constitute humus . This stability implies that humus integrates into the permanent structure of the soil , thereby
improving it . Humification can occur naturally in soil or artificially in the production of compost . Organic matter is humified by a combination of
saprotrophic fungi , bacteria , microbes and animals such as earthworms , nematodes , protozoa , and arthropods .
</item 11>

<item 12>
Humus
Mycologia. 94 : 377 -- 383 . doi : 10.2307 / 3761771 . Jump up ^ González - Pérez , M. ; Vidal Torrado , P. ; Colnago , L.A. ; Martin - Neto , L. ; Otero , X.L.
; Milori , D.M.B.P. ; Haenel Gomes , F. ( 2008 ) . `` 13C NMR and FTIR spectroscopy characterization of humic acids in spodosols under tropical rain forest in
southeastern Brazil '' . Geoderma. 146 : 425 -- 433 . doi : 10.1016 / j. geoderma. 2008.06. 018 . Jump up ^ Knicker , H. ; Almendros , G. ; González - Vila ,
F.J. ; Lüdemann , H.D. ; Martin , F. ( 1995 ) . `` 13C and 15N NMR analysis of some fungal melanins in comparison with soil organic matter '' . Organic
Geochemistry.
</item 12>

<item 13>
Humus
; Façanha , A.R. ( 2013 ) . `` Plant physiology as affected by humified organic matter '' . Theoretical and Experimental Plant Physiology. 25 : 13 -- 25 . doi :
10.1590 / S2197 - 00252013000100003 . Retrieved 30 August 2014 . Jump up ^ Olness , A. ; Archer , D. ( 2005 ) . `` Effect of organic carbon on available water
in soil '' . Soil Science . 170 : 90 -- 101 . doi : 10.1097 / 00010694 - 200502000 - 00002 . Jump up ^ Effect of Organic Carbon on Available Water in Soil :
Soil Science Jump up ^ Kikuchi , R ( 2004 ) . `` Deacidification effect of the litter layer on forest soil during snowmelt runoff : laboratory experiment and
its basic formularization for simulation modeling '' . Chemosphere. 54 ( 8 ) : 1163 -- 1169 . doi : 10.1016 / j. chemosphere. 2003.10.
</item 13>

<item 14>
Humus
^ Jump up to : Szalay , A ( 1964 ) . `` Cation exchange properties of humic acids and their importance in the geochemical enrichment of UO2++ and other cations
'' . Geochimica et Cosmochimica Acta. 28 : 1605 -- 1614 . doi : 10.1016 / 0016 - 7037 ( 64 ) 90009 - 2 . ^ Jump up to : Elo , S. ; Maunuksela , L. ; Salkinoja -
Salonen , M. ; Smolander , A. ; Haahtela , K. ( 2006 ) . `` Humus bacteria of Norway spruce stands : plant growth promoting properties and birch , red fescue
and alder colonizing capacity '' . FEMS Microbiology Ecology. 31 : 143 -- 152 . doi : 10.1111 / j. 1574 - 6941.2000. tb00679. x . ^ Jump up to : Vreeken - Buijs
, M.J.
</item 14>

<item 15>
Humus
x . ^ Jump up to : Vreeken - Buijs , M.J. ; Hassink , J. ; Brussaard , L. ( 1998 ) . `` Relationships of soil microarthropod biomass with organic matter and
pore size distribution in soils under different land use '' . Soil Biology and Biochemistry . 30 : 97 -- 106 . doi : 10.1016 / S0038 - 0717 ( 97 ) 00064 - 3 .
Jump up ^ Eyheraguibel , B. ; Silvestrea , J. Morard ( 2008 ) . `` Effects of humic substances derived from organic waste enhancement on the growth and mineral
nutrition of maize '' . Bioresource Technology . 99 : 4206 -- 4212 . doi : 10.1016 / j. biortech. 2007.08. 082 . Jump up ^ Zandonadi , D.B. ; Santos , M.P. ;
Busato , J.G. ; Peres , L.E.P. ; Façanha , A.R. ( 2013 ) .
</item 15>

<item 16>
Humus
Stability ( edit ) Much of the humus in most soils has persisted for more than 100 years , rather than having been decomposed into CO , and can be regarded as
stable ; this organic matter has been protected from decomposition by microbial or enzyme action because it is hidden ( occluded ) inside small aggregates of
soil particles , or tightly sorbed or complexed ) to clays . Most humus that is not protected in this way is decomposed within 10 years and can be regarded as
less stable or more labile . Stable humus contributes few plant - available nutrients in soil , but it helps maintain its physical structure . A very stable
form of humus is formed from the slow oxidation of soil carbon after the incorporation of finely powdered charcoal into the topsoil . This process is speculated
to have been important in the formation of the very fertile Amazonian terra preta do Indio . Horizons ( edit ) Humus has a characteristic black or dark brown
color and is organic due to an accumulation of organic carbon . Soil scientists use the capital letters O , A , B , C , and E to identify the master horizons ,
and lowercase letters for distinctions of these horizons .
</item 16>

<item 17>
Humus
Humus has a characteristic black or dark brown color and is an accumulation of organic carbon . Besides the three major soil horizons of ( A ) surface / topsoil
, ( B ) subsoil , and ( C ) substratum , some soils have an organic horizon ( O ) on the very surface . Hard bedrock ( R ) is not in a strict sense soil . In
soil science , humus ( derived in 1790 -- 1800 from the Latin humus for earth , ground ) denominates the fraction of soil organic matter that is amorphous and
without the `` cellular cake structure characteristic of plants , micro-organisms or animals . '' Humus significantly affects the bulk density of soil and
contributes to its retention of moisture and nutrients . In agriculture , `` humus '' sometimes also is used to describe mature or natural compost extracted
from a woodland or other spontaneous source for use as a soil conditioner . It is also used to describe a topsoil horizon that contains organic matter ( humus
type , humus form , humus profile ) . Humus is the dark organic matter that forms in soil when dead plant and animal matter decays .
</item 17>

<item 18>
Humus
doi : 10.1111 / j. 1365 - 2486.2012. 02665. x . Retrieved 30 August 2014 . Jump up ^ Oades , J.M. ( 1984 ) . `` Soil organic matter and structural stability :
mechanisms and implications for management '' . Plant and soil . 76 : 319 -- 337 . doi : 10.1007 / BF02205590 . Retrieved 30 August 2014 . Jump up ^ Lehmann ,
J. , Kern , D.C. , Glaser , B. , Woods , W.I. , 2004 . Amazonian Dark Earths : origin , properties , management . Springer , 523 pp. ISBN 978 - 1 - 4020 - 1839
- 8 Jump up ^ Hargitai , L ( 1993 ) . `` The soil of organic matter content and humus quality in the maintenance of soil fertility and in environmental
protection '' . Landscape and Urban Planning . 27 ( 2 -- 4 ) : 161 -- 167 .
</item 18>

<item 19>
Humus
; Lundberg , J. ( 1995 ) . `` The humus profile - concept , class and reality '' . Geoderma. 40 : 17 -- 36 . doi : 10.1016 / 0016 - 7061 ( 87 ) 90011 - 5 . Jump
up ^ Di Giovanni1 , C. ; Disnar , J.R. ; Bichet , V. ; Campy , M. ( 1998 ) . `` Sur la présence de matières organiques mésocénozoïques dans des humus actuels (
bassin de Chaillexon , Doubs , France ) '' . Comptes Rendus de l'Académie des Sciences , Série IIA. 326 : 553 -- 559 . doi : 10.1016 / S1251 - 8050 ( 98 ) 80206
- 1 . Jump up ^ Nicolas Bernier and Jean - François Ponge ( 1994 ) . `` Humus form dynamics during the sylvogenetic cycle in a mountain spruce forest '' ( PDF )
.
</item 19>

<item 20>
Humus
Most soils have three major horizons : the surface horizon ( A ) , the subsoil ( B ) , and the substratum ( C ) . Some soils have an organic horizon ( O ) on
the surface , but this horizon can also be buried . The master horizon ( E ) is used for subsurface horizons that have significantly lost minerals ( eluviation
) . Bedrock , which is not soil , uses the letter R . Benefits of soil organic matter and humus ( edit ) The importance of chemically stable humus is thought by
some to be the fertility it provides to soils in both a physical and chemical sense , though some agricultural experts put a greater focus on other features of
it , such as its ability to suppress disease . It helps the soil retain moisture by increasing microporosity , and encourages the formation of good soil
structure . The incorporation of oxygen into large organic molecular assemblages generates many active , negatively charged sites that bind to positively
charged ions ( cations ) of plant nutrients , making them more available to the plant by way of ion exchange . Humus allows soil organisms to feed and reproduce
, and is often described as the `` life - force '' of the soil .
</item 20>
=== END ITEM id=af1d415653930c8f ===
