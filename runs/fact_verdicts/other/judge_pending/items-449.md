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

=== ITEM id=46f76a08a34230c7 ===
Gold sentences and facts:
Sentence 0: The National Legal Aid & Defender Association ( NLADA ) is the oldest and largest national , nonprofit membership organization devoted to advocating equal justice for all Americans and was established in 1911 .
  Fact 0.0: The National Legal Aid & Defender Association (NLADA) is the oldest national membership organization.
  Fact 0.1: The National Legal Aid & Defender Association (NLADA) is the largest national membership organization.
  Fact 0.2: The National Legal Aid & Defender Association (NLADA) is nonprofit.
  Fact 0.3: The National Legal Aid & Defender Association (NLADA) is devoted to advocating equal justice for all Americans.
  Fact 0.4: The National Legal Aid & Defender Association (NLADA) was established in 1911.

Retrieved items:
<item 1>
American Bar Association Model Rules of Professional Conduct
However , the Model Rules have been adopted , in whole or in part , and sometimes in variation , as the rules of professional conduct for attorneys in 49 states
, the District of Columbia , and four of the five inhabited U.S. territories . The rules of professional conduct or professional responsibility adopted in a
particular state are legally enforceable against the lawyers of that state as well as any lawyer practicing there on a pro hac vice basis . On December 17 ,
2008 , New York announced that it would finally abandon the old ABA Model Code of Professional Responsibility ( the last state to do so ) and adopt a heavily
modified version of the ABA Model Rules , effective April 1 , 2009 . New York 's version of the Model Rules was created by adjusting the standard Model Rules to
reflect indigenous New York rules that had been incorporated over the years into its version of the Model Code .
</item 1>

<item 2>
American Bar Association Model Rules of Professional Conduct
California ( edit ) California still has its own set of unique rules governing professional attorney conduct . Although many of the rules are similar and
sometimes identical to the ABA Model Rules , the California rules differ markedly from the ABA models in both format , scope and content . For example , under
the ABA Model Rules , an attorney may be disciplined for the appearance of impropriety , regardless whether any actual impropriety occurred ; whereas the
California rules permit discipline for only actual impropriety . This reflects the nature of California law . It is unlikely that California will ever adopt the
ABA Model Rules apart beyond harmonising the format and existing California rules that are identical or nearly identical to ABA Model Rules . Reasons for this
reluctance include the fact there are more than 280,000 attorneys licensed in California , so a drastic change from the existing rules to completely different
rules would shock the profession and , ultimately , would most likely fail . Additionally , many of California 's rules of professional conduct are established
by statute and , thus , would require action by the California Legislature to change them ; or , alternatively , action by the people of California through the
voter initiative process .
</item 2>

<item 3>
American Bar Association Model Rules of Professional Conduct
This is due to California law and public policy being so markedly different from the rest of the country in so many ways . For example , California is one of
only four states where covenants not to compete are void as against public policy ; and it is one of only three states where trusts are presumed to be revocable
unless the trust instrument explicitly states the trust is irrevocable ( whereas the opposite is true in the other 47 states ) . By way of comparative example ,
California has long held the position that clients must be encouraged to speak candidly to their legal counsel about both past and future actions knowing their
statements will be held in complete confidence . Their counsel can then explain the relevant law to them and urge them to conform their future conduct to the
law , thus promoting lawful conduct . In contrast , ABA Model Rule 1.6 contains exceptions to confidentiality for both violent and nonviolent ( e.g. financial )
future crimes , which California believes creates a strong disincentive for clients to discuss their future plans with their attorneys - but for which the
client might chose to comply with the law instead of violating it .
</item 3>

<item 4>
American Bar Association Model Rules of Professional Conduct
In 2001 , the Commission for the Revision of the Rules of Professional Conduct of the State Bar of California began a comprehensive revision of the California
rules that would , among other things , convert them into a localized version of the ABA Model Rules . However , the Commission 's progress had been extremely
slow , simply because there are so many substantive and structural differences between the California rules and the ABA models . In October 2010 , the State Bar
of California formally adopted the Commission 's report , recommending adoption of 67 proposed changes to harmonise the California Rules of Professional Conduct
with the ABA Model Rules of Professional Responsibility . On September 19 , 2014 , however , for reasons that were not fully explained , the Supreme Court of
California rejected all of the proposed revisions and returned them to the State Bar . The Court 's letter directed the State Bar to start the process all over
again with a new Commission , and to submit a new set of revised rules by March 31 , 2017 . Professional regulation ( edit ) Except for the Patent Bar , there
is no national legal profession in the United States but there are 56 separate legal professions .
</item 4>

<item 5>
National Legal Aid & Defender Association
NLADA is the only national membership organization devoted exclusively to ensuring legal representation for individuals who can not afford an attorney . NLADA
serves the equal justice community in two major ways : providing products and services and as a national voice in public policy and legislative debates on the
many issues affecting the equal justice community . NLADA also serves as a resource for those seeking more information on equal justice in the United States .
In recent years , the NLADA has honored individuals and organizations with a variety of awards at its annual conferences . Awards range from the Mary Ellen
Hamilton award , which recognizes a client of a legal aid or defender organization , to the Clara Shortridge Foltz Award , which honors organizations that have
pioneered important innovations in the field . Notable recipients of NLADA awards include former Attorney General Janet Reno , Bronx Defenders attorney David
Feige , and Hillary Clinton . Paul D. Borman was Chief Federal Defender , Legal Aid & Defender Association of Detroit , from 1979 to 1994 . He was the first
federal defender to be appointed to the federal bench , in 1994 .
</item 5>

<item 6>
National Legal Aid & Defender Association
However , the system established was not suffice in meeting the needs of the poor and in the early 1960s a new model for legal services programs emerged . This
new model was based on the philosophy that legal services should be a component of an overall anti-poverty effort . The Ford Foundation was one of the original
supporters of this model . Subsequently , in 1964 came the passage of the Economic Opportunity Act , which launched the war on poverty and mandated federal
funds to be allocated for the first time to fund legal services to the poor . However , this law did not specifically provide for legal services and it took
many years and attempts to finally devise a federal construct to support legal aid for the low - income community . After years of research and advocacy , the
Legal Services Corporation Act was enacted in 1974 by President Richard Nixon . This program flourished and has evolved over the years to become the
organization nationally recognized as the Legal Services Corporation . Over the years legal aid has evolved into a comprehensive program that provides legal
assistance to low - income people regardless of race , ethnicity or gender .
</item 6>

<item 7>
National Legal Aid & Defender Association
Other municipalities followed suit , and in the first decades of the 20th century most major cities had opened legal aid societies . In 1911 , legal aid
societies joined together to form the National Alliance of Legal Aid Societies . Arthur von Briesen of the Legal Aid Society of New York was the first president
of the organization that became the National Legal Aid & Defender Association ( NLADA ) in 1949 . The concept of free legal assistance for the poor was promoted
by the publication of Reginald Heber Smith 's Justice and the Poor in 1919 . Smith challenged the legal profession to consider it an obligation to see that
access to justice was available to all , without regard to ability to pay . `` Without equal access to the law , '' he wrote , `` the system not only robs the
poor of their only protection , but places in the hands of their oppressors the most powerful and ruthless weapon ever invented . As a result of Smith 's book ,
the American Bar Association created the Special Committee on Legal Aid Work . By the middle of the 20th century , virtually every major metropolitan area had
some kind of legal aid program .
</item 7>

<item 8>
Bar examination
Retrieved 2017 - 01 - 23 . Jump up ^ California Bar Background information , accessed April 21 , 2009 Archived May 10 , 2009 , at the Wayback Machine . Jump up
^ William Burnham , Introduction to the Law and Legal System of the United States , 4th ed . ( St. Paul : Thomson West , 2006 ) , 135 . Jump up ^ LaCrosse ,
Nikki ( 2011 - 11 - 25 ) . `` ' Guidelines on Reciprocity or ' Admission on Motion ' among the States as per American Bar Association ' '' . LawCrossing.com .
Archived from the original on 2017 - 01 - 23 . Retrieved 2017 - 01 - 23 . Jump up ^ Mark E. Steiner , `` International Conference on Legal Education Reform :
Cram Schooled '' , 24 Wis . Int'l L.J. 377 , 392 ( 2006 ) .
</item 8>

<item 9>
American Bar Association Model Rules of Professional Conduct
In contrast to most Commonwealth countries , where transactional lawyers and litigators are separately licensed as `` solicitors '' and `` barristers , ''
respectively ; all American attorneys are licensed to practice as both solicitors and barristers ( therefore these terms are almost never used ) . Likewise ,
whereas solicitors in England and Wales are professionally self - regulated by the private - sector Law Society of England and Wales while barristers are self -
regulated by the private - sector General Council of the Bar , attorneys in all states except California , all territories and the District of Columbia are
generally regulated by the public sector judicial branch of state , district or territorial government , as officers of the court . The legal profession in
California is regulated jointly by the California Supreme Court , mostly through its agency the State Bar of California and by the California Legislature ,
which exercises legislative control over all professions . Within the public sector regulatory agencies , boards and organisations , officers are invariably
licensed members of the pertinent profession while key managerial and general staff typically are not . The Executive Director and Deputy Executive Director of
the State Bar of California , for example , are active members of the State Bar .
</item 9>

<item 10>
National Legal Aid & Defender Association
He was the first federal defender to be appointed to the federal bench , in 1994 . See also ( edit ) Human rights portal Law portal Legal aid in the United
States References ( edit ) Jump up ^ `` Legal Aid Societies , '' MSN Encantra , ( 1 ) . Archived November 1 , 2009 . Jump up ^ `` The History of the Legal Aid
Society , '' The Legal Aid Society , http://www.legal-aid.org/en/aboutus/ourhistory.aspx Jump up ^ `` Ethical Culture and the Ongoing Quest for Social Justice ,
'' The Ethical Culture Society of Bergen County , NJ , ( 2 ) Jump up ^ `` Would Keep Law and Charity Apart ; Legal Aid Society Refuses to Amalgamate with the
Charities Conference '' . The New York Times . November 16 , 1912 . Jump up ^ Justice and the Poor , Reginald Heber Smith , 1919 Jump up ^ `` NLADA : About
NLADA -- Awards , '' National Legal Aid & Defender Association , http://www.nlada.org/About/About_Awards Jump up ^ `` Judge Paul D. Borman '' .
</item 10>

<item 11>
American Bar Association Model Rules of Professional Conduct
American Bar Association Model Rules of professional conduct - wikipedia American Bar Association Model Rules of professional conduct Jump to : navigation ,
search Professional responsibility Duties to the client Confidentiality Avoiding conflict of interest Due diligence and Competence ( law ) Avoid commingling
Avoid self - dealing Effective assistance Avoid fee splitting Withdrawal from representation Duties to the court Disclosure of perjury Disclosure of adverse
authority Duties to the profession Limitations on legal advertising Report misconduct Sources of law ABA Model Rules Penalties for misconduct Disbarment
Judicial misconduct The ABA Model Rules of Professional Conduct , created by the American Bar Association ( ABA ) , are a set of rules that prescribe baseline
standards of legal ethics and professional responsibility for lawyers in the United States . They were promulgated by the ABA House of Delegates upon the
recommendation of the Kutak Commission in 1983 . The rules are merely recommendations , or models , ( hence the name `` Model Rules '' ) and are not themselves
binding . However , having a common set of Model Rules facilitates a common discourse on legal ethics , and simplifies professional responsibility training as
well as the day - to - day application of such rules .
</item 11>

<item 12>
American Bar Association Model Rules of Professional Conduct
Even though New York did not adopt the Model Rules verbatim , the advantage of adopting its overall structure is that it simplifies the professional
responsibility training of New York lawyers , and makes it easier for out - of - state lawyers to conform their conduct to New York rules by simply comparing
their home state 's version of the Model Rules to New York 's version . In June 2009 , the Supreme Court of Maine approved the adoption of the Model Rules in
that state , effective August 1 , 2009 . Among the portions of the Model Rules that the Maine Rules of Professional Conduct do not include is Model Rule 1.8 ( j
) ( 2002 ) categorically prohibiting sexual relations between lawyer and client . In March 2015 , the Supreme Court of the Commonwealth of the Northern Mariana
Islands adopted its current Rules of Attorney Discipline and Procedure , which incorporates the ABA Model Rules by reference and expands upon them by adding
another 22 local rules of professional conduct . California ( edit ) California still has its own set of unique rules governing professional attorney conduct .
</item 12>

<item 13>
National Legal Aid & Defender Association
National legal aid & Defender Association - wikipedia National legal aid & Defender Association Jump to : navigation , search The National Legal Aid & Defender
Association ( NLADA ) is the oldest and largest national , nonprofit membership organization devoted to advocating equal justice for all Americans and was
established in 1911 . Contents ( hide ) 1 History 2 See also 3 References 4 External links History ( edit ) The Fourteenth Amendment to the United States
Constitution and its Equal Protection Clause provides Equal justice under law . Beginning in the late 1800s and throughout the early years of the 20th century ,
the American legal profession expressed its commitment to the concept of free legal assistance for poor people in the form of legal aid societies and bar
association legal aid committees . The first legal aid society , The German Society of New York , was founded in 1876 to protect German immigrants from
exploitation . Subsequently , the agency 's protection was extended to others and in 1890 it became the Legal Aid Society of New York . In 1888 , the Ethical
Culture Society of Chicago established by the Bureau of Justice was the first agency to offer legal assistance to individuals regardless of nationality , race
or gender .
</item 13>

<item 14>
American Bar Association Model Rules of Professional Conduct
Another important factor is that the legal profession is regulated very differently in California than it is in the rest of the United States . Outside of
California , the profession is regulated solely by the judicial branch of state government . Within California , the State Bar of California operates as a state
government agency under the supervision of the California Supreme Court ; but the State Bar was created by the California Legislature , and the Legislature has
full power to regulate the legal profession , if it so wishes . In particular , the State Bar can not collect annual member dues unless and until the California
Legislature passes an annual State Bar Dues Bill , which the governor must sign into law . When Governor Pete Wilson vetoed the dues bill in 1997 , the State
Bar effectively shut down operations except for self - funded activities like the California Bar Exam . In 2010 , Governor Arnold Schwarzenegger vetoed the dues
bill but a crisis was averted on that occasion . But the most important reason the California Bar is reluctant to adopt the ABA Model Rules is that most members
believe the ABA Model Rules would not sufficiently protect the California public from harm .
</item 14>

<item 15>
American Bar Association Model Rules of Professional Conduct
While either of their secretaries could be a member of the State Bar , they most likely are not . Similarly , the Board of Trustees that oversee the business
operations of the State Bar of California under supervision of the California Supreme Court is legally required to be a mix of attorneys licensed to practice in
California and `` public members '' who may not be licensed attorneys . So , while American attorneys are regulated by public sector agencies instead of private
sector law societies , most of the people who develop the regulatory policies are practising attorneys and sitting judges , so there is a degree of self -
regulation but not nearly to the same degree that solicitors and barristers in England and Wales , and other Commonwealth jurisdictions are self - regulated by
private sector associations . See also ( edit ) American Bar Association Model Code of Professional Responsibility American Bar Association References ( edit )
Jump up ^ Press Release : New Attorney Rules of Professional Conduct Announced , Communications Office of the New York Courts , 17 December 2008 .
</item 15>

<item 16>
American Bar Association Model Rules of Professional Conduct
As of 2015 , 49 states and four territories have adopted the rules in whole or in part , of which the most recent to do so was the Commonwealth of the Northern
Mariana Islands in March 2015 . California is the only state that has not adopted the ABA Model Rules , while Puerto Rico is the only U.S. jurisdiction outside
of confederation has not adopted them but instead has its own Código de Ética Profesional . Contents ( hide ) 1 State , commonwealth and territorial adoptions
of the Rules 1.1 California 2 Professional regulation 3 See also 4 References 5 External links State , Commonwealth and territorial adoptions of the Rules (
edit ) The American Bar Association is a private sector voluntary professional association . As such , it has no lawmaking power or regulatory authority , but
it is just like any other nongovernmental bar association . Accordingly , the Model Rules are not legally binding on ABA members or within any particular
jurisdiction .
</item 16>

<item 17>
American Bar Association Model Rules of Professional Conduct
External links ( edit ) The ABA Model Rules of Professional Conduct Pre-2002 Changes to the Model Rules since its adoption in 1983 from Cornell Law School
Retrieved from `` https://en.wikipedia.org/w/index.php?title=American_Bar_Association_Model_Rules_of_Professional_Conduct&oldid=789593953 '' Categories : 1983
in law Legal ethics Codes of conduct American Bar Association United States law 1983 documents Hidden categories : Articles containing potentially dated
statements from 2015 All articles containing potentially dated statements Talk Contents About Wikipedia 한국어 Suomi Edit links This page was last edited on 8 July
2017 , at 08 : 30 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree
to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
American Bar Association Model Rules of Professional Conduct
Jump up ^ http://www.mebaroverseers.org/attorney_regulation/maine_conduct_rules.html Jump up ^
http://www.maine.gov/tools/whatsnew/index.php?topic=mebar_overseers_bar_rules&id=88185&v=article Jump up ^ http://www.cnmilaw.org/pdf/court_rules/R07.pdf
Northern Mariana Islands Rules of Attorney Discipline and Procedure . ^ Jump up to : Rogers , Joan C. ( 2 October 2014 ) . `` California Justices Tell State Bar
to Redo Proposals for Updating Lawyer Conduct Rules '' . ABA / BNA Lawyers ' Manual on Professional Conduct . Bloomberg BNA . Retrieved 15 October 2014 . ^ Jump
up to : Zitrin , Richard ( 10 October 2014 ) . `` Viewpoint : State Supreme Court Resets Ethics Rewrite '' . The Recorder . ALM Media Properties , LLC .
Retrieved 15 October 2014 . Jump up ^ http://www.calbar.ca.gov/AboutUs/BoardofTrustees.aspx Board of Trustees , State Bar of California .
</item 18>

<item 19>
Forensic firearm examination
Another report issued in 2016 by the United States President 's Council of Advisors on Science and Technology confirmed the NAS 's findings , finding only one
appropriately designed study that examined the rate of false positives and reliability amongst firearm examiners . See also ( edit ) Ballistics Crime
reconstruction References ( edit ) ^ Jump up to : Hamby , James ( Summer 1999 ) . `` The History of Firearm and Toolmark Identification '' . Association of
Firearm and Tool Mark Examiners Journal . 31 ( 3 ) . Retrieved January 16 , 2016 . ^ Jump up to : Steele , Lisa ( 2008 ) . `` Ballistics '' ( PDF ) . Science
for Lawyers . American Bar Association . Retrieved January 19 , 2016 . Jump up ^ Thompson , Robert ( 2010 ) . `` Firearm Identification in the Forensic Science
Laboratory '' ( PDF ) . National District Attorneys Association . Retrieved January 19 , 2016 . Jump up ^ Borchard , Edwin ( 1932 ) . `` Stielow and Green '' (
PDF ) .
</item 19>

<item 20>
Animal rights movement
An inclusive movement with strong group solidarity would decrease opportunity costs associated with participating ( e.g. , social stigmatization , lack of
alternatives , legal persecution ) and thus serve to increase and sustain participation in the movement . Current status of the movement ( edit ) The movement
is no longer viewed as hovering on the fringe . In the 1980s and 1990s , it was joined by a wide variety of academics and professionals , including lawyers ,
physicians , psychologists , veterinarians , and former vivisectionists , and is now a common subject of study in philosophy departments in Europe and North
America . Animal law courses are taught in 92 out of 180 law schools in the U.S. , and the movement has gained the support of senior legal scholars , including
Alan Dershowitz and Laurence Tribe of Harvard Law School . Chapters of animal rights law have been created in several state bar associations , and resolutions
related to animal rights are regularly proposed within the American Bar Association . In the 1980s , the movement became associated with punk subculture and
ideologies , particularly straight edge hardcore punk in the United States and anarcho - punk in the United Kingdom .
</item 20>
=== END ITEM id=46f76a08a34230c7 ===

=== ITEM id=0d865976a2a8d7e8 ===
Gold sentences and facts:
Sentence 0:  At the 2002 Commonwealth Games she won a silver medal with Sara Petersen in the women's doubles, and a bronze medal in the mixed team.
  Fact 0.0: She won a silver medal at the 2002 Commonwealth Games.
  Fact 0.1: She won the silver medal with Sara Petersen in the women's doubles at the 2002 Commonwealth Games.
  Fact 0.2: She won a bronze medal in the mixed team at the 2002 Commonwealth Games.
Sentence 1: The 2002 Commonwealth Games, officially known as the XVII Commonwealth Games and commonly known as Manchester 2002 were held in Manchester, England, from 25 July to 4 August 2002.
  Fact 1.0: The 2002 Commonwealth Games were officially known as the XVII Commonwealth Games.
  Fact 1.1: The 2002 Commonwealth Games were commonly known as Manchester 2002.
  Fact 1.2: The 2002 Commonwealth Games were held in Manchester, England.
  Fact 1.3: The 2002 Commonwealth Games were held from 25 July to 4 August 2002.

Retrieved items:
<item 1>
2014 Rogers Cup – Women's Doubles
Jelena Janković and Katarina Srebotnik were the defending champions, but they chose not to compete together.

 Janković played alongside Klára Koukalová, but lost in the second round to Michaëlla Krajicek and Barbora Záhlavová-Strýcová.

 Srebotnik teamed up with Květa Peschke, but lost in the second round to Chan Hao-ching and Chan Yung-jan.

<br>
</item 1>

<item 2>
2010 Toray Pan Pacific Open – Doubles
Alisa Kleybanova and Francesca Schiavone were the defending champions.

 Both were present, but competed with different partners.Kleybanova competed with Hsieh Su-wei, but lost in the first round to Benešová and Záhlavová-Strýcová,
while Schiavone competed with Tathiana Garbin, however withdrew before their quarterfinal match against Lisa Raymond and Rennae Stubbs.
</item 2>

<item 3>
2009 Hansol Korea Open – Doubles
Chuang Chia-jung and Hsieh Su-wei were the defending champion, but Hsieh chose not to participate that year.

 Chuang partnered with Yan Zi, but they lost in the semifinals against Chan Yung-jan and Abigail Spears.

Chan Yung-jan and Abigail Spears won in the final 6–3, 6–4 against Carly Gullickson and Nicole Kriz.
</item 3>

<item 4>
1999 Italian Open – Women's Doubles
The 1999 Italian Open – Doubles was the doubles event of the fifty-fifth edition of the tennis tournament played at Rome, Italy, the most prestigious tennis
tournament in Southern Europe.

 It was the fifth WTA Tier I tournament of the year, and part of the European claycourt season.

 Virginia Ruano Pascual and Paola Suárez were the defending champions, but lost to Martina Hingis and Anna Kournikova in the quarterfinals.
</item 4>

<item 5>
2010 US Open – Mixed Doubles
Carly Gullickson and Travis Parrott were the defending champions, but lost in the first round to Gisela Dulko and Pablo Cuevas 2–6, 4–6.
</item 5>

<item 6>
Nicole Gordon (badminton)
Nicole Gordon (born 17 March 1976 in Lower Hutt, New Zealand) is a female badminton player from New Zealand.

 At the 2002 Commonwealth Games she won a silver medal with Sara Petersen in the women's doubles, and a bronze medal in the mixed team.
</item 6>

<item 7>
1983 Donnay Indoor Championships – Doubles
Pavel Složil and Sherwood Stewart were the defending champions, but Složil did not participate this year.

 Stewart partnered Ferdi Taygan, losing in the first round.
</item 7>

<item 8>
2010 Australian Open – Mixed Doubles
Sania Mirza and Mahesh Bhupathi were the defending champions.

 They accepted the invitation for the tournament, but withdrew before their match against Carly Gullickson and Bernard Tomic and were replaced by Akgul
Amanmuradova and Rik de Voest.
</item 8>

<item 9>
1999 Copa Colsanitas – Doubles
The 1999 Copa Colsanitas – Doubles was the doubles event of the second edition of the Copa Colsanitas; a WTA Tier IV tournament and the most prestigious women's
tennis tournament held in Colombia and Hispanic America.

 Janette Husárová and Paola Suárez were the defending champions but only Suárez competed that year with Laura Montalvo.
</item 9>

<item 10>
2002 Commonwealth Games
The 2002 Commonwealth Games, officially known as the XVII Commonwealth Games and commonly known as Manchester 2002 were held in Manchester, England, from 25
July to 4 August 2002.

 The 2002 Games were to be hosted in the United Kingdom to coincide with the Golden Jubilee of Elizabeth II, head of the Commonwealth, and Manchester was
selected for the 2002 Games ahead of London.

 The XVII Commonwealth Games was, prior to the 2012 Summer Olympics, the largest multi-sport event ever to be held in the UK, eclipsing the London 1948 Summer
Olympics in numbers of teams and athletes participating.

 In terms of sports and events, the 2002 Games were the largest Commonwealth Games in history featuring 281 events across 17 sports.
</item 10>

<item 11>
Tosin Oke
Tosin Oke (born 1 October 1980 in London, England) is a Nigerian track and field athlete, who competes in the triple jump.

 Born a dual national, he initially competed for Great Britain.

 He set the current UK junior indoor record and was 1 cm shy of the outdoor junior record.

 He was the 1999 European Athletics Junior Championships Champion, and came 5th at the 2002 Commonwealth Games.

 After multiple indoor and outdoor UK titles, he later switched to compete for Nigeria.

 Since competing for Nigeria he has won back-to-back African Championships in Athletics titles and the Commonwealth Games championship and is the current
All-Africa Games Champion.

 At the 2012 Summer Olympics Oke finished seventh in the triple jump final, the best Nigerian result of the Games.
</item 11>

<item 12>
1982 U.S. Pro Indoor – Doubles
Marty Riessen and Sherwood Stewart were the defending champions, but Riessen did not participate this year.

 Stewart partnered Ferdi Taygan, finishing runner-up.
</item 12>

<item 13>
1999 Egger Tennis Festival – Doubles
The 1999 Egger Tennis Festival – Singles was the singles event of the twenty-ninth edition of the Egger Tennis Festival; a WTA Tier IV tournament and the second
most prestigious women's tennis tournament held in Austria.

 Laura Montalvo and Paola Suárez were the defending champions, but they didn't compete together this year.

 Montalvo played with Olga Lugina as the third seed, while Suárez teamed up with Virginia Ruano Pascual as the second seed.
</item 13>

<item 14>
2017 Apia International Sydney – Women's Doubles
Martina Hingis and Sania Mirza were the defending champions, but chose not to participate together this year.

 Hingis played alongside Coco Vandeweghe, but lost in the quarterfinals to Tímea Babos and Anastasia Pavlyuchenkova.

 Mirza teamed up with Barbora Strýcová, but lost in the final to Babos and Pavlyuchenkova, 4–6, 4–6.
</item 14>

<item 15>
1982 US Open – Mixed Doubles
Anne Smith and Kevin Curren were the defending champions and won in the final 6–7, 7–6 (7–4), 7–6 (7–5) against Barbara Potter and Ferdi Taygan.
</item 15>

<item 16>
2015 Apia International Sydney – Women's Doubles
Tímea Babos and Lucie Šafářová were the defending champions, but chose not to participate together.

 Babos played alongside Kristina Mladenovic, but lost in the semifinals to Raquel Kops-Jones and Abigail Spears.

 Šafářová teamed up with Belinda Bencic, but lost in the first round to Kimiko Date-Krumm and Karolína Plíšková.

<br>
</item 16>

<item 17>
2007 Kremlin Cup – Women's Doubles
Květa Peschke and Francesca Schiavone were the defending champions, but Schiavone chose not to participate, and only Peschke competed that year.
</item 17>

<item 18>
2005 Challenge Bell – Doubles
Carly Gullickson and María Emilia Salerni were the defending champions, but Gullickson decided not to participate this year.

 Salerni partnered with Marion Bartoli, but withdrew from their semifinal match against Līga Dekmeijere and Ashley Harkleroad.
</item 18>

<item 19>
Nicole Strausak
Nicole Strausak (born October 21, 1971) is a Swiss curler who retired from competitive curling in March 2005.

 Amongst other awards, she received a World Junior Silver medal in 1991, a European Silver medal in 1993 and a World Silver medal in 2000.

 In 1999, at the European Curling Championships in Chamonix, as well as receiving a Bronze medal, she was awarded the Fair Play & Friendly Award by her fellow
athletes for her conduct and attitude, on and off the ice.
</item 19>

<item 20>
2006 Generali Ladies Linz – Doubles
Gisela Dulko and Květa Peschke were the defending champions, but competed this year with different partners.

 Dulko teamed up with Michaëlla Krajicek and lost in first round to Eleni Daniilidou and Jasmin Wöhr, while Peschke teamed up with Francesca Schiavone and had
to withdrew in their semifinal match (against Corina Morariu and Katarina Srebotnik) as Schiavone had her right knee injured.
</item 20>
=== END ITEM id=0d865976a2a8d7e8 ===

=== ITEM id=526206e52b44afa8 ===
Gold sentences and facts:
Sentence 0: A muscle relaxant is a drug that affects skeletal muscle function and decreases the muscle tone . It may be used to alleviate symptoms such as muscle spasms , pain , and hyperreflexia . The term `` muscle relaxant '' is used to refer to two major therapeutic groups : neuromuscular blockers and spasmolytics . Neuromuscular blockers act by interfering with transmission at the neuromuscular end plate and have no central nervous system ( CNS ) activity . They are often used during surgical procedures and in intensive care and emergency medicine to cause temporary paralysis . Spasmolytics , also known as `` centrally acting '' muscle relaxants , are used to alleviate musculoskeletal pain and spasms and to reduce spasticity in a variety of neurological conditions . While both neuromuscular blockers and spasmolytics are often grouped together as muscle relaxants , the term is commonly used to refer to spasmolytics only .
  Fact 0.0: A muscle relaxant is a drug that affects skeletal muscle function.
  Fact 0.1: A muscle relaxant decreases muscle tone.
  Fact 0.2: A muscle relaxant may be used to alleviate muscle spasms.
  Fact 0.3: A muscle relaxant may be used to alleviate pain.
  Fact 0.4: A muscle relaxant may be used to alleviate hyperreflexia.
  Fact 0.5: The term 'muscle relaxant' is used to refer to two major therapeutic groups.
  Fact 0.6: The two major therapeutic groups referred to by 'muscle relaxant' are neuromuscular blockers and spasmolytics.
  Fact 0.7: Neuromuscular blockers act by interfering with transmission at the neuromuscular end plate.
  Fact 0.8: Neuromuscular blockers have no central nervous system (CNS) activity.
  Fact 0.9: Neuromuscular blockers are often used during surgical procedures.
  Fact 0.10: Neuromuscular blockers are often used in intensive care and emergency medicine.
  Fact 0.11: Neuromuscular blockers are used to cause temporary paralysis.
  Fact 0.12: Spasmolytics are also known as 'centrally acting' muscle relaxants.
  Fact 0.13: Spasmolytics are used to alleviate musculoskeletal pain and spasms.
  Fact 0.14: Spasmolytics are used to reduce spasticity in a variety of neurological conditions.
  Fact 0.15: Neuromuscular blockers and spasmolytics are often grouped together as muscle relaxants.
  Fact 0.16: The term 'muscle relaxant' is commonly used to refer to spasmolytics only.

Retrieved items:
<item 1>
Muscle relaxant
Eur. J. Neurosci. 12 ( 2 ) : 701 -- 14 . doi : 10.1046 / j. 1460 - 9568.2000. 00955. x . PMID 10712650 . Jump up ^ Young RR , Wiegner AW ( 1987 ) . ``
Spasticity '' . Clin. Orthop . Relat . Res. 219 : 50 -- 62 . PMID 3581584 . Jump up ^ `` The Effects of Muscle Relaxant Drugs Are Powerful '' . Retrieved 2010 -
07 - 09 . Jump up ^ `` Cyclobenzaprine - Oral '' . Retrieved 2010 - 07 - 09 . Jump up ^ `` Carisoprodolx '' . Retrieved 2010 - 07 - 09 . Jump up ^ `` Side
Effects of Metaxalone -- for the Consumer '' . Retrieved 2010 - 07 - 09 . Jump up ^ `` Precautions '' . Retrieved 2010 - 07 - 09 .
</item 1>

<item 2>
Muscle relaxant
In general , muscle relaxants are not approved by FDA for long - term use . However , rheumatologists often prescribe cyclobenzaprine nightly on a daily basis
to increase stage 4 sleep . By increasing this sleep stage , patients feel more refreshed in the morning . Improving sleep is also beneficial for patients who
have fibromyalgia . Muscle relaxants such as tizanidine are prescribed in the treatment of tension headaches . Diazepam and carisoprodol are not recommended for
older adults , pregnant women , or people who suffer depression or for those with a history of drug or alcohol addiction . Mechanism ( edit ) Because of the
enhancement of inhibition in the CNS , most spasmolytic agents have the side effects of sedation , drowsiness and may cause dependence with long - term use .
Several of these agents also have abuse potential , and their prescription is strictly controlled . The benzodiazepines , such as diazepam , interact with the
GABA receptor in the central nervous system . While it can be used in patients with muscle spasm of almost any origin , it produces sedation in most individuals
at the doses required to reduce muscle tone .
</item 2>

<item 3>
The passage lists references on muscle relaxants, including pharmacology texts, a review of neuromuscular blockade, WHO classifications of centrally acting
relaxants and dantrolene, research on dantrolene as a direct-acting skeletal muscle relaxant, and a study of GABAergic control of spinal locomotor networks. It
also cites Mayo Clinic material and brief-history webpages.
</item 3>

<item 4>
Muscle relaxant
Mayo Clinic . Last Updated : April 1 , 2007 . Retrieved on September 19 , 2007 . ^ Jump up to : Miller , R.D. ( 1998 ) . `` Skeletal Muscle Relaxants '' . In
Katzung , B.G. Basic & Clinical Pharmacology ( 7th ed . ) . Appleton & Lange . pp. 434 -- 449 . ISBN 0 - 8385 - 0565 - 1 . Jump up ^ Bowman WC ( January 2006 )
. `` Neuromuscular block '' . Br. J. Pharmacol. 147 Suppl 1 : S277 -- 86 . doi : 10.1038 / sj. bjp. 0706404 . PMC 1760749 . PMID 16402115 . Jump up ^ `` Brief
History '' . Retrieved 2010 - 07 - 09 . Jump up ^ `` Brief History '' . Retrieved 2010 - 07 - 09 . Jump up ^ Craig , C.R. ; Stitzel , R.E.
</item 4>

<item 5>
Muscle relaxants include spasmolytics for musculoskeletal pain or neurological spasticity, direct-acting dantrolene, and neuromuscular blockers used for
temporary paralysis in surgery or critical care. Baclofen acts at GABA-B receptors; tizanidine reduces spinal reflex activity. Nondepolarizing blockers inhibit
acetylcholine receptors; succinylcholine causes sustained depolarization. Evidence for common pain treatments is weak, with no clear superior drug.
</item 5>

<item 6>
Muscle relaxant
Contents ( hide ) 1 History 2 Neuromuscular blockers 3 Spasmolytics 3.1 Terminology 3.2 Clinical use 3.3 Mechanism 4 Side effects 5 See also 6 References 7
External links History ( edit ) The earliest known use of muscle relaxant drugs was by natives of the Amazon Basin in South America who used poison - tipped
arrows that produced death by skeletal muscle paralysis . This was first documented in the 16th century , when European explorers encountered it . This poison ,
known today as curare , led to some of the earliest scientific studies in pharmacology . Its active ingredient , tubocurarine , as well as many synthetic
derivatives , played a significant role in scientific experiments to determine the function of acetylcholine in neuromuscular transmission . By 1943 ,
neuromuscular blocking drugs became established as muscle relaxants in the practice of anesthesia and surgery . The U.S. Food and Drug Administration ( FDA )
approved the use of carisoprodol in 1959 , metaxalone in August 1962 , and cyclobenzaprine in August 1977 .
</item 6>

<item 7>
Muscle relaxant
Muscle relaxant - wikipedia Muscle relaxant Jump to : navigation , search This article is about skeletal muscle relaxants . For information on smooth muscle
relaxants , see Antispasmodic . A muscle relaxant is a drug that affects skeletal muscle function and decreases the muscle tone . It may be used to alleviate
symptoms such as muscle spasms , pain , and hyperreflexia . The term `` muscle relaxant '' is used to refer to two major therapeutic groups : neuromuscular
blockers and spasmolytics . Neuromuscular blockers act by interfering with transmission at the neuromuscular end plate and have no central nervous system ( CNS
) activity . They are often used during surgical procedures and in intensive care and emergency medicine to cause temporary paralysis . Spasmolytics , also
known as `` centrally acting '' muscle relaxants , are used to alleviate musculoskeletal pain and spasms and to reduce spasticity in a variety of neurological
conditions . While both neuromuscular blockers and spasmolytics are often grouped together as muscle relaxants , the term is commonly used to refer to
spasmolytics only .
</item 7>

<item 8>
Skeletal muscle relaxants include centrally acting drugs such as baclofen, tizanidine, diazepam, orphenadrine, methocarbamol and carisoprodol, and directly
acting dantrolene. Peripheral neuromuscular blockers include non-depolarizing agents (e.g., rocuronium, atracurium) and depolarizing succinylcholine; botulinum
toxin inhibits acetylcholine release. Older, rarely
</item 8>

<item 9>
The references cover skeletal muscle relaxants’ clinical use and pharmacology, including treatment of arthritis-related symptoms, tension headache, motor
disorders, and spasticity. They discuss tizanidine and how monoamines affect spinal reflex pathways, alongside general reports on drug effects and consumer
guidance on cyclobenzaprine, carisoprodol, metaxalone side effects, and precautions.
</item 9>

<item 10>
Spasmolytic muscle relaxants reduce motor-neuron-driven muscle contractions by increasing inhibition or decreasing excitation. They may mimic or enhance
inhibitory substances such as GABA. Although traditionally called “centrally acting” because many act in the cortex, brain stem, or spinal cord, the term is
inaccurate: some, including dantrolene, do not act in the CNS.
</item 10>

<item 11>
Muscle relaxants reduce skeletal-muscle tone and may relieve spasms, pain, or hyperreflexia. They comprise neuromuscular blockers, which interrupt neuromuscular
transmission without CNS activity and cause temporary paralysis during surgery or critical care, and spasmolytics, commonly called muscle relaxants, which treat
musculoskeletal spasms and pain or neurological spasticity. Their history includes Amazonian curare, documented by Europeans in the 16th century; tubocur
</item 11>

<item 12>
Muscle relaxant
( Feb 2008 ) . `` Skeletal muscle relaxants '' . Pharmacotherapy. 28 ( 2 ) : 207 -- 13 . doi : 10.1592 / phco. 28.2. 207 . PMID 18225966 . Jump up ^ `` When Are
Muscle Relaxers Prescribed For Arthritis Patients ? '' . Retrieved 2010 - 07 - 09 . Jump up ^ MedlinePlus Encyclopedia Tension Headache Jump up ^ `` Muscle
Relaxants '' . Retrieved 2010 - 07 - 09 . Jump up ^ Rang , H.P. ; Dale , M.M. ( 1991 ) . `` Drugs Used in Treating Motor Disorders '' . Pharmacology ( 2nd ed .
) . Churchill Livingston . pp. 684 -- 705 . ISBN 044304483X . Jump up ^ Standaert , D.G. ; Young , A.B. ( 2001 ) . `` Treatment Of Central Nervous System
Degerative Disorders '' . In Goodman , L.S.
</item 12>

<item 13>
Muscle relaxant
Chemical diagram of pancuronium , with red lines indicating the two acetylcholine `` molecules '' in the structure Spasmolytics ( edit ) Main article :
antispasmodic A view of the spinal cord and skeletal muscle showing the action of various muscle relaxants -- black lines ending in arrow heads represent
chemicals or actions that enhance the target of the lines , blue lines ending in squares represent chemicals or actions that inhibition the target of the line
The generation of the neuronal signals in motor neurons that cause muscle contractions are dependent on the balance of synaptic excitation and inhibition the
motor neuron receives . Spasmolytic agents generally work by either enhancing the level of inhibition , or reducing the level of excitation . Inhibition is
enhanced by mimicking or enhancing the actions of endogenous inhibitory substances , such as GABA . Terminology ( edit ) Because they may act at the level of
the cortex , brain stem or spinal cord , or all three areas , they have traditionally been referred to as `` centrally acting '' muscle relaxants . However , it
is now known not every agent in this class has CNS activity ( e.g. dantrolene ) , so this name is inaccurate .
</item 13>

<item 14>
Evidence for muscle relaxants is low quality; none is clearly superior, and benefits alongside NSAIDs are uncertain. Sedation, dizziness, drowsiness,
dependence, abuse potential, and drug interactions limit use, so choice depends on tolerability, adverse effects, and cost. They are mainly used for
neurological spasticity; tizanidine may treat tension headaches, and cyclobenzaprine may improve sleep, including in fibromyalgia. Diazepam acts via GABA but
commonly
</item 14>

<item 15>
Muscle relaxant
PMID 17909209 . ^ Jump up to : van Tulder MW , Touray T , Furlan AD , Solway S , Bouter LM ( 2003 ) . Van Tulder , Maurits W , ed . `` Muscle relaxants for
non-specific low back pain '' . Cochrane Database Syst Rev ( 2 ) : CD004252 . doi : 10.1002 / 14651858. CD004252 . PMID 12804507 . CS1 maint : Multiple names :
authors list ( link ) ^ Jump up to : Beebe FA , Barkin RL , Barkin S ( 2005 ) . `` A clinical and pharmacologic review of skeletal muscle relaxants for
musculoskeletal conditions '' . Am J Ther. 12 ( 2 ) : 151 -- 71 . doi : 10.1097 / 01. mjt. 0000134786.50087. d8 . PMID 15767833 . Jump up ^ See , S. ; Ginzburg
, R. ( Feb 2008 ) . `` Skeletal muscle relaxants '' .
</item 15>

<item 16>
Muscle relaxant
Retrieved 2010 - 07 - 09 . External links ( edit ) Skeletal Muscle Relaxants at the US National Library of Medicine Medical Subject Headings ( MeSH ) Skeletal
muscle relaxants ( M03 ) Peripherally acting ( primarily antinicotinic , NMJ block ) Non-depolarizing Curare alkaloids Alcuronium Dimethyltubocurarine
Tubocurarine 4 ° ammonium agents ultra-short duration : Gantacurium short duration : Mivacurium Chandonium intermediate duration : Atracurium Cisatracurium
Fazadinium Rocuronium Vecuronium long duration : Doxacurium Dimethyltubocurarine Pancuronium Pipecuronium Laudexium Gallamine unsorted : Hexafluronium (
Hexafluorenium ) Depolarizing Choline derivatives : Suxamethonium ( Succinylcholine ) Polyalkylene derivatives : Hexamethonium ACh release inhibitors Botulinum
toxin Centrally acting Carbamic acid esters Carisoprodol Cyclarbamate Difebarbamate Febarbamate Meprobamate Phenprobamate Styramate Tybamate
</item 16>

<item 17>
Muscle relaxant
Other skeletal muscle relaxants of that type used around the world come from a number of drug categories and other drugs used primarily for this indication
include orphenadrine ( anticholinergic ) , chlorzoxazone , tizanidine ( clonidine relative ) , diazepam , tetrazepam and other benzodiazepines , mephenoxalone ,
methocarbamol , dantrolene , baclofen , Drugs once but no longer or very rarely used to relax skeletal muscles include meprobamate , barbiturates , methaqualone
, glutethimide and the like ; some subcategories of opioids have muscle relaxant properties , and some are marketed in combination drugs with skeletal and / or
smooth muscle relaxants such as whole opium products , some ketobemidone , piritramide and fentanyl preparations and Equagesic . Neuromuscular blockers ( edit )
Detailed view of a neuromuscular junction : 1 . Presynaptic terminal 2 . Sarcolemma 3 . Synaptic vesicle 4 . Nicotinic acetylcholine receptor 5 .
</item 17>

<item 18>
“Centrally acting muscle relaxant” remains common terminology, though dantrolene acts directly on muscle; “spasmolytic” is synonymous with antispasmodic.
Carisoprodol, cyclobenzaprine, metaxalone, and methocarbamol treat musculoskeletal pain but are not first-line and offer limited advantage over standard
treatments. Baclofen reduces spasticity via GABA-B activity and may relieve pain; tizanidine suppress
</item 18>

<item 19>
Muscle relaxant
dantrolene ) , so this name is inaccurate . Most sources still use the term `` centrally acting muscle relaxant '' . According to MeSH , dantrolene is usually
classified as a centrally acting muscle relaxant . The World Health Organization , in its ATC , uses the term `` centrally acting agents '' , but adds a
distinct category of `` directly acting agents '' , for dantrolene . Use of this terminology dates back to at least 1973 . The term `` spasmolytic '' is also
considered a synonym for antispasmodic . Clinical use ( edit ) Spasmolytics such as carisoprodol , cyclobenzaprine , metaxalone , and methocarbamol are commonly
prescribed for low back pain or neck pain , fibromyalgia , tension headaches and myofascial pain syndrome . However , they are not recommended as first - line
agents ; in acute low back pain , they are not more effective than paracetamol or nonsteroidal anti-inflammatory drugs ( NSAIDs ) , and in fibromyalgia they are
not more effective than antidepressants .
</item 19>

<item 20>
Muscle relaxant
x . PMID 9928310 . Jump up ^ Young , R.R. , ed. ( 1994 ) . `` Symposium : Role of tizanidine in the treatment of spasticity '' . Neurology . 44 ( Suppl 9 ) : 1
. PMID 7970005 . Jump up ^ Bras H , Jankowska E , Noga B , Skoog B ( 1990 ) . `` Comparison of Effects of Various Types of NA and 5 - HT Agonists on
Transmission from Group II Muscle Afferents in the Cat '' . The European Journal of Neuroscience. 2 ( 12 ) : 1029 -- 39 . doi : 10.1111 / j. 1460 - 9568.1990.
tb00015. x . PMID 12106064 . Jump up ^ Jankowska E , Hammar I , Chojnicka B , Hedén CH ( 2000 ) . `` Effects of monoamines on interneurons in four spinal reflex
pathways from group I and / or group II muscle afferents '' .
</item 20>
=== END ITEM id=526206e52b44afa8 ===
