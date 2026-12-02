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

=== ITEM id=72502c46657920c8 ===
Gold sentences and facts:
Sentence 0: Operation Lighthouse was the name given to the failed experimental launch of four Aggregate 3 liquid-fuel rockets by Wernher von Braun and Walter Dornberger on the German island of Greifswalder Oie in December 1937.
  Fact 0.0: Operation Lighthouse was the name given to a failed experimental launch.
  Fact 0.1: The Operation Lighthouse launch involved four Aggregate 3 liquid-fuel rockets.
  Fact 0.2: Wernher von Braun conducted the Operation Lighthouse launch.
  Fact 0.3: Walter Dornberger conducted the Operation Lighthouse launch.
  Fact 0.4: The Operation Lighthouse launch took place on the German island of Greifswalder Oie.
  Fact 0.5: The Operation Lighthouse launch took place in December 1937.
Sentence 1: Major-General Dr. Walter Robert Dornberger (6 September 1895 – 27 June 1980) was a German Army artillery officer whose career spanned World War I and World War II.
  Fact 1.0: Major-General Dr. Walter Robert Dornberger was born on 6 September 1895.
  Fact 1.1: Walter Robert Dornberger died on 27 June 1980.
  Fact 1.2: Walter Robert Dornberger was a German Army artillery officer.
  Fact 1.3: Walter Robert Dornberger's career spanned World War I.
  Fact 1.4: Walter Robert Dornberger's career spanned World War II.

Retrieved items:
<item 1>
Man Will Conquer Space Soon!
Man Will Conquer Space Soon!

 was the title of a famous series of 1950s magazine articles in "Collier's" detailing Wernher von Braun's plans for manned spaceflight.

 Edited by Cornelius Ryan, the individual articles were authored by such space notables of the time as Willy Ley, Fred Lawrence Whipple, Dr. Joseph Kaplan, Dr.
Heinz Haber, and von Braun.

 The articles were illustrated with paintings and drawings by Chesley Bonestell, Fred Freeman, and Rolf Klep, some of the finest magazine illustrators of the
time.
</item 1>

<item 2>
Hans Schlegel
Hans Wilhelm Schlegel (Überlingen, 3 August 1951) is a German physicist, an ESA astronaut, and a veteran of two NASA Space Shuttle missions.
</item 2>

<item 3>
Walter Dornberger
Major-General Dr. Walter Robert Dornberger (6 September 1895 – 27 June 1980) was a German Army artillery officer whose career spanned World War I and World War
II.

 He was a leader of Nazi Germany's V-2 rocket program and other projects at the Peenemünde Army Research Center.
</item 3>

<item 4>
Hasso von Wedel (general)
Hasso von Wedel (20 November 1898 – 3 January 1961) was a German general who commanded the Wehrmacht Propaganda Troops during World War II.

 He was directly subordinate to the head of OKW Operations Staff ("Wehrmachtführungsstab, WFSt.")

, General Alfred Jodl.

 Wedel's Propaganda Department had control over the propaganda units and served to mediate between them and the Reich Propaganda Ministry of Joseph Goebbels.
</item 4>

<item 5>
Ulrich Walter
Prof. Dr. Ulrich Hans Walter (born February 9, 1954) is a German physicist/engineer and a former DFVLR astronaut.
</item 5>

<item 6>
Max Ophüls
Maximillian Oppenheimer (6 May 1902 – 26 March 1957), known as Max Ophüls (] ), was a German-born film director who worked in Germany (1931–1933), France
(1933–1940 and 1950–1957), and the United States (1947–1950).

 He made nearly 30 films, the latter ones being especially notable: "La Ronde" (1950), "Le Plaisir" (1952), "The Earrings of Madame de..." (1953) and "Lola
Montès" (1955).
</item 6>

<item 7>
Von Braun (crater)
von Braun, named after the rocket pioneer Wernher von Braun, is a lunar crater located near the northwestern limb of the Moon.

 It lies along the western edge of the Oceanus Procellarum, to the northeast of the crater Lavoisier.

 The northeastern rim of this crater is on the edge of the Sinus Roris, a bay feature in the northwestern part of the Oceanus Procellarum.

 Due to its proximity to the limb, this crater appears significantly foreshortened when viewed from the Earth.
</item 7>

<item 8>
Ulf Merbold
Dr. Ulf Dietrich Merbold (born June 20, 1941) is the first West German citizen and second German native (after Sigmund Jähn) to have flown in space.

 He is also the first member of the European Space Agency Astronaut Corps to participate in a spaceflight mission and the first non-US citizen to reach orbit in
a US spacecraft.

 In 1983, he and Byron Lichtenberg became the first Payload Specialists to fly on the shuttle.
</item 8>

<item 9>
Anton Schwarzkopf
Anton Schwarzkopf (8 July 1924 – 30 July 2001) was a German engineer of amusement rides, and founder of the Schwarzkopf Industries Company, which built numerous
amusement rides and large roller coasters for both amusement parks and traveling funfairs.
</item 9>

<item 10>
Operation Lighthouse (1937)
Operation Lighthouse was the name given to the failed experimental launch of four Aggregate 3 liquid-fuel rockets by Wernher von Braun and Walter Dornberger on
the German island of Greifswalder Oie in December 1937.
</item 10>

<item 11>
Magnus von Braun
Magnus "Mac" Freiherr von Braun (10 May 1919 – 21 June 2003) was a German chemical engineer, Luftwaffe aviator, and rocket scientist at Peenemünde, the
Mittelwerk, and after emigrating to the United States via Operation Paperclip, at Fort Bliss.

 He was the brother of Sigismund and Wernher von Braun.
</item 11>

<item 12>
John Christiansen
John “Chris” Christiansen (May 1, 1923 － September 12, 1998) was the chief military test pilot for Lockheed California Company for over 30 years.

 He might be most known for having performed Lockheed S-3 Viking's maiden flight on January 21, 1972.

 His assignments also included the initial test flights of Lockheed P-3 Orion.

 Christiansen was born in Oslo, Norway in 1923 and became an American citizen in 1939.

 He later served in the U.S. Navy during World War II and the Korean Conflict.

 He began experimental flying for Lockheed Martin in 1953, and worked there until his retirement in 1984.

 He was a fellow at Society of Experimental Test Pilots.
</item 12>

<item 13>
Sigmund Jähn
Sigmund Werner Paul Jähn (born 13 February 1937) is a German cosmonaut and pilot, who in 1978 became the first East German (and German native) to fly in space
as part of the Soviet Union's Interkosmos programme.
</item 13>

<item 14>
Von Braun Center for Science &amp; Innovation
The Von Braun Center for Science & Innovation (VCSI ) is a non-profit research and development organization based in Huntsville, Alabama and is named for
pioneering aerospace engineer Wernher von Braun.

 VCSI is affiliated with NASA, Department of Defense and other federal government agencies.
</item 14>

<item 15>
Mount Von Braun
Mount Von Braun ( ) is a mountain (3,275 m) located 4 nautical miles (7 km) south of Mount Sabine in the Admiralty Mountains.

 Mapped by United States Geological Survey (USGS) from surveys and U.S. Navy air photos, 1960–63.

 Named by Advisory Committee on Antarctic Names (US-ACAN) for Wernher von Braun of the National Aeronautics and Space Administration, a visitor at McMurdo
Station, 1966–67.
</item 15>

<item 16>
Von Braun Ferry Rocket
Von Braun Ferry Rocket was a concept design for a shuttle spacecraft that was developed by Wernher von Braun in a seminal series of early-1950s Collier's
magazine articles, Man Will Conquer Space Soon!

 by Wernher von Braun "et al." The Ferry Rocket concept has evolved over time.
</item 16>

<item 17>
Ernst Messerschmid
Prof. Dr. Ernst Willi Messerschmid (born May 21, 1945) is a German physicist and former astronaut.
</item 17>

<item 18>
Walter Cunningham
Ronnie Walter Cunningham (born March 16, 1932), (Col, USMCR, Ret.)

, better known as Walter Cunningham, is a retired American astronaut.

 In 1968, he was a Lunar Module Pilot on the Apollo 7 mission.

 He was NASA's third civilian astronaut (after Neil Armstrong and Elliot See), and has also been a fighter pilot, physicist, entrepreneur, venture capitalist,
author of "The All-American Boys", lecturer, and host of the radio show "Lift-off to Logic".

 Walter Cunningham attended UCLA.
</item 18>

<item 19>
Herbert Büchs
Herbert Büchs (20 November 1913 – 19 May 1996) was a Lieutenant General of the German Air Force and a former Luftwaffe staff officer in Nazi Germany's
Oberkommando der Wehrmacht (OKW) during World War II.

 As second adjutant to General Alfred Jodl with the rank of Major he is notable for being present in the conference room when the 20 July plot bomb exploded in
1944.
</item 19>

<item 20>
Eberhard Köllner
Eberhard Köllner (born 29 September 1939 in Stassfurt, Germany) was selected for Soyuz 31 as the backup for Sigmund Jähn.
</item 20>
=== END ITEM id=72502c46657920c8 ===

=== ITEM id=2db7c621596e2f47 ===
Gold sentences and facts:
Sentence 0: The ABA Model Rules of Professional Conduct , created by the American Bar Association ( ABA ) , are a set of rules that prescribe baseline standards of legal ethics and professional responsibility for lawyers in the United States . They were promulgated by the ABA House of Delegates upon the recommendation of the Kutak Commission in 1983 . The rules are merely recommendations , or models , ( hence the name `` Model Rules '' ) and are not themselves binding . However , having a common set of Model Rules facilitates a common discourse on legal ethics , and simplifies professional responsibility training as well as the day - to - day application of such rules . As of 2015 , 49 states and four territories have adopted the rules in whole or in part , of which the most recent to do so was the Commonwealth of the Northern Mariana Islands in March 2015 . California is the only state that has not adopted the ABA Model Rules , while Puerto Rico is the only U.S. jurisdiction outside of confederation has not adopted them but instead has its own Código de Ética Profesional .
  Fact 0.0: The ABA Model Rules of Professional Conduct were created by the American Bar Association (ABA).
  Fact 0.1: The ABA Model Rules of Professional Conduct are a set of rules.
  Fact 0.2: The ABA Model Rules prescribe baseline standards of legal ethics for lawyers in the United States.
  Fact 0.3: The ABA Model Rules prescribe baseline standards of professional responsibility for lawyers in the United States.
  Fact 0.4: The ABA House of Delegates promulgated the rules upon the recommendation of the Kutak Commission.
  Fact 0.5: The Kutak Commission's recommendation came in 1983.
  Fact 0.6: The rules are merely recommendations, or models.
  Fact 0.7: The name Model Rules reflects that the rules are recommendations or models.
  Fact 0.8: The rules are not themselves binding.
  Fact 0.9: Having a common set of Model Rules facilitates a common discourse on legal ethics.
  Fact 0.10: Having a common set of Model Rules simplifies professional responsibility training.
  Fact 0.11: Having a common set of Model Rules simplifies the day-to-day application of such rules.
  Fact 0.12: As of 2015, 49 states and four territories had adopted the rules in whole or in part.
  Fact 0.13: The most recent jurisdiction to adopt the rules as of 2015 was the Commonwealth of the Northern Mariana Islands.
  Fact 0.14: The Commonwealth of the Northern Mariana Islands adopted the rules in March 2015.
  Fact 0.15: California is the only state that has not adopted the ABA Model Rules.
  Fact 0.16: Puerto Rico is the only U.S. jurisdiction outside of confederation that has not adopted the ABA Model Rules.
  Fact 0.17: Puerto Rico has its own Codigo de Etica Profesional instead.

Retrieved items:
<item 1>
American Bar Association Model Rules of Professional Conduct
Even though New York did not adopt the Model Rules verbatim , the advantage of adopting its overall structure is that it simplifies the professional
responsibility training of New York lawyers , and makes it easier for out - of - state lawyers to conform their conduct to New York rules by simply comparing
their home state 's version of the Model Rules to New York 's version . In June 2009 , the Supreme Court of Maine approved the adoption of the Model Rules in
that state , effective August 1 , 2009 . Among the portions of the Model Rules that the Maine Rules of Professional Conduct do not include is Model Rule 1.8 ( j
) ( 2002 ) categorically prohibiting sexual relations between lawyer and client . In March 2015 , the Supreme Court of the Commonwealth of the Northern Mariana
Islands adopted its current Rules of Attorney Discipline and Procedure , which incorporates the ABA Model Rules by reference and expands upon them by adding
another 22 local rules of professional conduct . California ( edit ) California still has its own set of unique rules governing professional attorney conduct .
</item 1>

<item 2>
Board of directors
Investopedia . Retrieved 24 May 2013 . Jump up ^ `` Executive Director '' . Business Dictionary . Retrieved 24 May 2013 . Jump up ^ Board Process Archived 20
February 2009 at the Wayback Machine . ^ Jump up to : `` Frequently Asked Questions about RONR ( Question 19 ) '' . The Official Robert 's Rules of Order Web
Site . The Robert 's Rules Association . Archived from the original on 26 July 2017 . Retrieved 24 December 2015 . Jump up ^ `` National Association of
Parliamentarians > > FAQ '' ... the 11th edition of Robert 's Rules of Order Newly Revised is the current edition of the most widely used reference for meeting
procedure and business rules in the English - speaking world . Jump up ^ Robert 2011 , p. 9 - 10,487 - 488 . Jump up ^ Robert III , Henry M. ; et al. ( 2011 ) .
Robert 's Rules of Order Newly Revised In Brief ( 2nd ed . ) . Philadelphia , PA : Da Capo Press . p.
</item 2>

<item 3>
American Bar Association Model Rules of Professional Conduct
However , the Model Rules have been adopted , in whole or in part , and sometimes in variation , as the rules of professional conduct for attorneys in 49 states
, the District of Columbia , and four of the five inhabited U.S. territories . The rules of professional conduct or professional responsibility adopted in a
particular state are legally enforceable against the lawyers of that state as well as any lawyer practicing there on a pro hac vice basis . On December 17 ,
2008 , New York announced that it would finally abandon the old ABA Model Code of Professional Responsibility ( the last state to do so ) and adopt a heavily
modified version of the ABA Model Rules , effective April 1 , 2009 . New York 's version of the Model Rules was created by adjusting the standard Model Rules to
reflect indigenous New York rules that had been incorporated over the years into its version of the Model Code .
</item 3>

<item 4>
American Bar Association Model Rules of Professional Conduct
As of 2015 , 49 states and four territories have adopted the rules in whole or in part , of which the most recent to do so was the Commonwealth of the Northern
Mariana Islands in March 2015 . California is the only state that has not adopted the ABA Model Rules , while Puerto Rico is the only U.S. jurisdiction outside
of confederation has not adopted them but instead has its own Código de Ética Profesional . Contents ( hide ) 1 State , commonwealth and territorial adoptions
of the Rules 1.1 California 2 Professional regulation 3 See also 4 References 5 External links State , Commonwealth and territorial adoptions of the Rules (
edit ) The American Bar Association is a private sector voluntary professional association . As such , it has no lawmaking power or regulatory authority , but
it is just like any other nongovernmental bar association . Accordingly , the Model Rules are not legally binding on ABA members or within any particular
jurisdiction .
</item 4>

<item 5>
American Bar Association Model Rules of Professional Conduct
External links ( edit ) The ABA Model Rules of Professional Conduct Pre-2002 Changes to the Model Rules since its adoption in 1983 from Cornell Law School
Retrieved from `` https://en.wikipedia.org/w/index.php?title=American_Bar_Association_Model_Rules_of_Professional_Conduct&oldid=789593953 '' Categories : 1983
in law Legal ethics Codes of conduct American Bar Association United States law 1983 documents Hidden categories : Articles containing potentially dated
statements from 2015 All articles containing potentially dated statements Talk Contents About Wikipedia 한국어 Suomi Edit links This page was last edited on 8 July
2017 , at 08 : 30 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree
to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 5>

<item 6>
Board of directors
( eds ) , Comparative Corporate Governance : The State of the Art and Emerging Research ( Clarendon 1998 ) KJ Hopt and PC Leyens , ' Board Models in Europe --
Recent Developments of Internal Corporate Governance Structures in Germany , the United Kingdom , France , and Italy ' ( 2004 ) EGCI Working Paper Robert ,
Henry M. ; et al. ( 2011 ) . Robert 's Rules of Order Newly Revised ( 11th ed . ) . Philadelphia , PA : Da Capo Press . ISBN 978 - 0 - 306 - 82020 - 5 .
Archived from the original on 26 July 2017 . External links ( edit ) Web site of the Board of a large U.S. university , illustrating a typical board 's
composition , duties , concerns , etc . Guidance on director 's duties ( Lemon & Co ) National Association of Corporate Directors European Directors and Board
Members Association Corporate Governance Board Leadership Training , Global Corporate Governance Forum BoardofDirectors.com.
</item 6>

<item 7>
American Bar Association Model Rules of Professional Conduct
Jump up ^ http://www.mebaroverseers.org/attorney_regulation/maine_conduct_rules.html Jump up ^
http://www.maine.gov/tools/whatsnew/index.php?topic=mebar_overseers_bar_rules&id=88185&v=article Jump up ^ http://www.cnmilaw.org/pdf/court_rules/R07.pdf
Northern Mariana Islands Rules of Attorney Discipline and Procedure . ^ Jump up to : Rogers , Joan C. ( 2 October 2014 ) . `` California Justices Tell State Bar
to Redo Proposals for Updating Lawyer Conduct Rules '' . ABA / BNA Lawyers ' Manual on Professional Conduct . Bloomberg BNA . Retrieved 15 October 2014 . ^ Jump
up to : Zitrin , Richard ( 10 October 2014 ) . `` Viewpoint : State Supreme Court Resets Ethics Rewrite '' . The Recorder . ALM Media Properties , LLC .
Retrieved 15 October 2014 . Jump up ^ http://www.calbar.ca.gov/AboutUs/BoardofTrustees.aspx Board of Trustees , State Bar of California .
</item 7>

<item 8>
American Bar Association Model Rules of Professional Conduct
In 2001 , the Commission for the Revision of the Rules of Professional Conduct of the State Bar of California began a comprehensive revision of the California
rules that would , among other things , convert them into a localized version of the ABA Model Rules . However , the Commission 's progress had been extremely
slow , simply because there are so many substantive and structural differences between the California rules and the ABA models . In October 2010 , the State Bar
of California formally adopted the Commission 's report , recommending adoption of 67 proposed changes to harmonise the California Rules of Professional Conduct
with the ABA Model Rules of Professional Responsibility . On September 19 , 2014 , however , for reasons that were not fully explained , the Supreme Court of
California rejected all of the proposed revisions and returned them to the State Bar . The Court 's letter directed the State Bar to start the process all over
again with a new Commission , and to submit a new set of revised rules by March 31 , 2017 . Professional regulation ( edit ) Except for the Patent Bar , there
is no national legal profession in the United States but there are 56 separate legal professions .
</item 8>

<item 9>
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
</item 9>

<item 10>
American Bar Association Model Rules of Professional Conduct
Another notable difference is that ABA Model Rule 1.8 ( j ) contains an outright ban on sexual relations between attorney and client ( unless the relationship
predated the legal representation ) , while California Rule 3 - 120 only prohibits sexual relationships , that Require or demand sexual relations with a client
incident to or as a condition of any professional representation ; or , 2 ) Employ coercion , intimidation , or undue influence in entering into sexual
relations with a client ; or , 3 ) Continue representation of a client with whom the member has sexual relations if such sexual relations cause the member to
perform legal services incompetently . The rule does not mention contracts for sexual services ( i.e. prostitution ) but as these contracts are criminally
illegal in California , it is arguably not necessary to specify them . A third major difference is that ABA Model Rule 4.1 prohibits an attorney from making a
`` false statement of material fact or law to a third person . '' While the ABA model expressly applies to any context in which a lawyer acts in a
representative capacity , California Rule 5 - 200 prohibits an attorney only from making false statements before a court .
</item 10>

<item 11>
Bar examination
However , many of the largest legal markets -- California , Florida , Illinois and Texas -- have so far chosen not to adopt the UBE . Among the concerns cited
with the adoption of the UBE were its absence of questions on state law and the fact that it would give the NCBE much greater power in the bar credentialing
process . As of January 2017 ,
</item 11>

<item 12>
American Bar Association Model Rules of Professional Conduct
While either of their secretaries could be a member of the State Bar , they most likely are not . Similarly , the Board of Trustees that oversee the business
operations of the State Bar of California under supervision of the California Supreme Court is legally required to be a mix of attorneys licensed to practice in
California and `` public members '' who may not be licensed attorneys . So , while American attorneys are regulated by public sector agencies instead of private
sector law societies , most of the people who develop the regulatory policies are practising attorneys and sitting judges , so there is a degree of self -
regulation but not nearly to the same degree that solicitors and barristers in England and Wales , and other Commonwealth jurisdictions are self - regulated by
private sector associations . See also ( edit ) American Bar Association Model Code of Professional Responsibility American Bar Association References ( edit )
Jump up ^ Press Release : New Attorney Rules of Professional Conduct Announced , Communications Office of the New York Courts , 17 December 2008 .
</item 12>

<item 13>
Bar examination
Retrieved 2017 - 01 - 23 . Jump up ^ California Bar Background information , accessed April 21 , 2009 Archived May 10 , 2009 , at the Wayback Machine . Jump up
^ William Burnham , Introduction to the Law and Legal System of the United States , 4th ed . ( St. Paul : Thomson West , 2006 ) , 135 . Jump up ^ LaCrosse ,
Nikki ( 2011 - 11 - 25 ) . `` ' Guidelines on Reciprocity or ' Admission on Motion ' among the States as per American Bar Association ' '' . LawCrossing.com .
Archived from the original on 2017 - 01 - 23 . Retrieved 2017 - 01 - 23 . Jump up ^ Mark E. Steiner , `` International Conference on Legal Education Reform :
Cram Schooled '' , 24 Wis . Int'l L.J. 377 , 392 ( 2006 ) .
</item 13>

<item 14>
Bar examination
2017 ) , South Dakota , Utah , Washington , West Virginia , Wisconsin , Wyoming . The MEE can cover any of the following areas : Business associations -- Agency
and partnership , corporations , limited liability companies Conflict of laws Constitutional law Contracts Criminal law and procedure Evidence Family law
Federal civil procedure Real property Torts Trusts and estates -- decedents ' estates ; trusts and future interests Uniform Commercial Code -- Article 3 ,
Negotiable Instruments ; Article 4 ( Bank Deposits and Collections ) ; Article 9 , Secured Transactions MEE questions are actually drafted by the NCBE Drafting
Committee , with the assistance of outside academics and practitioners who are experts in the fields being tested . After initial drafting , the questions are
pretested , analyzed by outside experts and a separate NCBE committee , reviewed by boards of bar examiners in the jurisdictions that use the test , and then
revised by the Drafting Committee in accordance with the results of this process . Each MEE question is accompanied by a grading guide , and the NCBE sponsors a
grading workshop on the weekend following the bar exam whose results are provided to bar examiners .
</item 14>

<item 15>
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
</item 15>

<item 16>
American Bar Association Model Rules of Professional Conduct
This is due to California law and public policy being so markedly different from the rest of the country in so many ways . For example , California is one of
only four states where covenants not to compete are void as against public policy ; and it is one of only three states where trusts are presumed to be revocable
unless the trust instrument explicitly states the trust is irrevocable ( whereas the opposite is true in the other 47 states ) . By way of comparative example ,
California has long held the position that clients must be encouraged to speak candidly to their legal counsel about both past and future actions knowing their
statements will be held in complete confidence . Their counsel can then explain the relevant law to them and urge them to conform their future conduct to the
law , thus promoting lawful conduct . In contrast , ABA Model Rule 1.6 contains exceptions to confidentiality for both violent and nonviolent ( e.g. financial )
future crimes , which California believes creates a strong disincentive for clients to discuss their future plans with their attorneys - but for which the
client might chose to comply with the law instead of violating it .
</item 16>

<item 17>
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
</item 17>

<item 18>
Board of directors
Common law duties of care and skill ( edit ) Traditionally , the level of care and skill which has to be demonstrated by a director has been framed largely with
reference to the non-executive director . In Re City Equitable Fire Insurance Co ( 1925 ) Ch 407 , it was expressed in purely subjective terms , where the court
held that : `` a director need not exhibit in the performance of his duties a greater degree of skill than may reasonably be expected from a person of his
knowledge and experience . '' ( emphasis added ) However , this decision was based firmly in the older notions ( see above ) that prevailed at the time as to
the mode of corporate decision making , and effective control residing in the shareholders ; if they elected and put up with an incompetent decision maker ,
they should not have recourse to complain . However , a more modern approach has since developed , and in Dorchester Finance Co Ltd v Stebbing ( 1989 ) BCLC 498
the court held that the rule in Equitable Fire related only to skill , and not to diligence . With respect to diligence , what was required was : `` such care
as an ordinary man might be expected to take on his own behalf . ''
</item 18>

<item 19>
Bar examination
jurisdictions . The MPT is generally paired with the MEE . Multistate Professional Responsibility Examination ( MPRE ) ( edit ) Main article : Multistate
Professional Responsibility Examination In almost all jurisdictions , the Multistate Professional Responsibility Examination ( MPRE ) , an ethics exam , is also
administered by the NCBE , which creates it and grades it . The MPRE is offered three times a year , in March , August and September , November Non-standardized
Examinations ( edit ) California and Pennsylvania draft and administer their own performance tests . California performance tests are three hours in length ( as
California has traditionally viewed the 90 - minute MPT as too short to meaningfully test anything , though is reverting to back to this format with its July ,
2017 , sitting ) and are far more difficult than the MPT . As noted above , essay questions are the most variable component of the bar exam . States emphasize
different areas of law in their essay questions depending upon their respective histories and public policy priorities .
</item 19>

<item 20>
American Bar Association Model Rules of Professional Conduct
Another important factor is that the legal profession is regulated very differently in California than it is in the rest of the United States . Outside of
California , the profession is regulated solely by the judicial branch of state government . Within California , the State Bar of California operates as a state
government agency under the supervision of the California Supreme Court ; but the State Bar was created by the California Legislature , and the Legislature has
full power to regulate the legal profession , if it so wishes . In particular , the State Bar can not collect annual member dues unless and until the California
Legislature passes an annual State Bar Dues Bill , which the governor must sign into law . When Governor Pete Wilson vetoed the dues bill in 1997 , the State
Bar effectively shut down operations except for self - funded activities like the California Bar Exam . In 2010 , Governor Arnold Schwarzenegger vetoed the dues
bill but a crisis was averted on that occasion . But the most important reason the California Bar is reluctant to adopt the ABA Model Rules is that most members
believe the ABA Model Rules would not sufficiently protect the California public from harm .
</item 20>
=== END ITEM id=2db7c621596e2f47 ===

=== ITEM id=0683c2861e4375a1 ===
Gold sentences and facts:
Sentence 0: Republic of Doyle is a Canadian comedy - drama television series set in St. John 's , Newfoundland and Labrador which aired on CBC Television from January 6 , 2010 to December 10 , 2014 .
  Fact 0.0: Republic of Doyle is a Canadian comedy-drama television series.
  Fact 0.1: Republic of Doyle is set in St. John's, Newfoundland and Labrador.
  Fact 0.2: Republic of Doyle aired on CBC Television.
  Fact 0.3: Republic of Doyle aired from January 6, 2010 to December 10, 2014.

Retrieved items:
<item 1>
*Republic of Doyle* is a CBC comedy-drama/police procedural set in St. John’s, following private investigators Jake Doyle, his father Mal, and their family and
colleagues. Created by Allan Hawco and others, it ran six seasons, 77 episodes, from 2010–14, earning awards and nominations and international broadcasts; the
complete series was released on DVD in 2016. The material also mentions *Delocated*’s 30 episodes and *Texas Flip N
</item 1>

<item 2>
*Republic of Doyle*’s complete series comprises 77 episodes and was listed for release on September 6, 2016. International broadcasts began in 2010, including
in South Africa, the UK, Australia, Brazil, Estonia, Serbia, and Bulgaria; later premieres included Poland (2012) and Germany (2013). In the United States, it
aired in weekend syndication on CW stations and other outlets; in the Netherlands, it aired weekdays on 13th Street until
</item 2>

<item 3>
Republic of Doyle
Season synopses ( edit ) Season one ( edit ) Premiering on January 6 , 2010 , the show introduces Allan Hawco as Jake Doyle and Sean McGinley as Mal Doyle as a
father and son pair of private investigators . The debut show also reveals relationship complications with Jake and his ex-wife Nikki and his new infatuation :
Leslie , the Inspector who works at the Royal Newfoundland Constabulary . While Jake tries to improve his relationship with Leslie , he discovers he may have
impregnated his ex-wife , but soon discovers the positive pregnancy test he found in her garbage can did not belong to her . After he realizes he is free from
the burden of having to deal with child - support , his relationship with Leslie develops as Nikki 's relationship with her new boyfriend grows . However ,
Leslie soon begins to decide whether her relationship with Jake will prove beneficial in the future . As Jake finalizes his divorce with Nikki , his
relationship status with Leslie improves to good friends . Yet Leslie 's focus quickly shifts to her new title as Sergeant after being promoted to the position
.
</item 3>

<item 4>
*Republic of Doyle* is a Canadian comedy-drama and police procedural created by Allan Hawco, Malcolm MacRury, and Perry Chafe. Set in St. John’s, Newfoundland
and Labrador, it stars Hawco, Seán McGinley, Lynda Boyd, and others. CBC Television aired its six seasons (77 episodes) from January 6, 2010, to December 10,
2014. Each episode runs about 44 minutes.
</item 4>

<item 5>
Republic of Doyle
Sloan gets into trouble and Jake must bail her out by making a deal with Vick Saul . Even though she was not cleared by her therapist after having a panic
attack on duty , Leslie lends a hand to the Doyle clan to try and clear Jake 's name before it is too late . When Leslie 's past disobedience on the force comes
to light , she must work harder than ever to save her job . Jake 's murder conviction comes front and center as the season comes to a final close with all the
Doyle family trying to clear his name . Episodes ( edit ) Main article : List of Republic of Doyle episodes Season Episodes Originally aired First aired Last
aired 12 January 6 , 2010 ( 2010 - 01 - 06 ) April 7 , 2010 ( 2010 - 04 - 07 ) 13 January 12 , 2011 ( 2011 - 01 - 12 ) April 6 , 2011 ( 2011 - 04 - 06 ) 13
January 11 , 2012 ( 2012 - 01 - 11 ) April 4 ,
</item 5>

<item 6>
Republic of Doyle
Republic of Doyle - wikipedia Republic of Doyle Jump to : navigation , search Republic of Doyle Genre Comedy - drama Police procedural Created by Allan Hawco
Malcolm MacRury Perry Chafe Starring Allan Hawco Seán McGinley Lynda Boyd Krystin Pellerin Mark O'Brien Marthe Bernard Bob Cole Opening theme `` Oh Yeah '' by
Great Big Sea Original language ( s ) English No. of seasons 6 No. of episodes 77 ( list of episodes ) Production Executive producer ( s ) Allan Hawco , John
Vatcher , Michael Levine Location ( s ) St. John 's , Newfoundland and Labrador , Canada Cinematography Malcolm Cross Running time 44 minutes Production company
( s ) Take the Shot Productions Fireworks ( seasons 1 - 2 ) Content Film ( season 3 - 6 ) Distributor Trifecta Entertainment & Media ( United States ) Release
Original network CBC Television Picture format 1080i ( HDTV ) Original release January 6 , 2010 -- December 10 , 2014 External links Website Republic of Doyle
is a Canadian comedy - drama television series set in St.
</item 6>

<item 7>
In *Republic of Doyle*, former cop Jake Doyle lives with his father, Malachy, and works as a private investigator alongside Mal and Rose. Protective of niece
Tinny, Jake is known for his black leather jacket and 1968 Pontiac GTO. He and Leslie become a couple in Season 4. In Season 5, Sloan claims to be his daughter,
but the claim is exposed as a scam that bankrupts the Doyles; she later leaves for Gander. Jake
</item 7>

<item 8>
The excerpt lists sources about *Republic of Doyle*, including season 1 and 2 releases, a 2010 TVSA entry, UKTV’s 2010 announcement, an ABC2 episode airdate
notice, and a 2012 article by Brad Newsome.
</item 8>

<item 9>
*Republic of Doyle* won the 2014 award for Best Cross-Platform Project, Fiction, for its “Ride-Along” app. It also received multiple Gemini Award nominations,
including Best Dramatic Series and acting, cinematography, design, and sound categories. Entertainment One released all six seasons on DVD in Canada.
</item 9>

<item 10>
Republic of Doyle
Jump up ^ Newsome , Brad ( 6 January 2012 ) . `` Republic of Doyle , Friday , January 6 '' . The Sydney Morning Herald . Retrieved 17 January 2012 . Jump up ^
Daniel MacEachern ( 2013 - 04 - 17 ) . `` ' Republic of Doyle ' headed for U.S. '' The Telegram . Retrieved 2014 - 11 - 21 . External links ( edit ) Television
in Canada portal Official website Republic of Doyle on IMDb Retrieved from `` https://en.wikipedia.org/w/index.php?title=Republic_of_Doyle&oldid=837889899 ''
Categories : 2010 Canadian television series debuts CBC Television shows Culture of St.
</item 10>

<item 11>
The excerpt lists two articles about *Republic of Doyle*: a 2012 Sydney Morning Herald piece and a 2013 Telegram article reporting the show was headed for the
U.S. It also links to the official website and IMDb, and categorizes the series as a 2010 Canadian television debut and a CBC Television show.
</item 11>

<item 12>
*Republic of Doyle* is a CBC crime drama set and filmed in St. John’s, Newfoundland and Labrador, airing January 2010–December 2014. Allan Hawco stars as
private investigator Jake Doyle, partnering with his retired-police-officer father Malachy (Seán McGinley) and stepmother Rose (Lynda Boyd). The cast also
includes Krystin Pellerin, Mark O’Brien, and Marthe Bernard. Allan Hawco co-created, wrote,
</item 12>

<item 13>
*Republic of Doyle* is a six-season series featuring Allan Hawco as Jake Doyle, alongside Seán McGinley (Malachy), Lynda Boyd (Rose), Krystin Pellerin (Leslie),
Mark O’Brien (Des), and Marthe Bernard (Tinny). Recurring cast includes Steve O’Connell, Jonathan Goad, Michelle Nolden, Krista Bridges, and others. The article
covers characters, season summaries, episodes, ratings, awards, DVD
</item 13>

<item 14>
Republic of Doyle
2015 TBA The Complete Series 77 September 6 , 2016 TBA International broadcasters ( edit ) Country Channel Premiere date South Africa Fox Entertainment 1 August
2010 United Kingdom Alibi 27 October 2010 Australia ABC2 ( season one ) 13th Street ( season two -- ) 6 November 2010 Brazil Globosat HD 11 November 2010
Estonia Fox Crime 11 September 2010 Serbia Fox Crime 14 October 2010 Bulgaria Fox Crime 4 December 2010 Poland TVP2 25 December 2012 Germany 13th Street 16
October 2013 United States CW Every Saturday and Sunday Netherlands 13th Street Until Friday 13 March 2015 , daily Monday - Friday Republic of Doyle is aired in
the USA on various stations via syndication . References ( edit ) Jump up ^ `` CBC winter season brings 3 new shows '' . cbc.ca , November 25 , 2009 . Jump up ^
`` Full Cast & Crew . '' IMDb . IMDb.com , n.d. Web . 17 Feb. 2014 . Jump up ^ `` Republic of Doyle renewed for 6th season '' .
</item 14>

<item 15>
Republic of Doyle
The character name is evocative of the character name , Bobby Crocker , and the actor who played him , Kevin Dobson , in the classic television series Kojak (
1973 -- 78 ) , starring Telly Savalas . Production ( edit ) The show is filmed in and around St. John 's , Newfoundland and Labrador . The show 's star , Allan
Hawco , is also executive producer / showrunner / co-creator and head writer of the show . Other producers include John Vatcher ( exec producer ) , Rob Blackie
, Perry Chafe ( co-creator and writer ) and Michael Levine . In 2013 , Republic of Doyle aired a fictional crossover with another CBC Television crime drama ,
Murdoch Mysteries . With the two shows set over 100 years apart , Hawco appeared on the November 25 , 2013 episode of Murdoch Mysteries as Jacob Doyle , a 19th
- century ancestor of Jake Doyle , while Yannick Bisson appeared on the January 29 , 2014 episode of Republic of Doyle as Detective Bill Murdoch , a 21st -
century descendant of his regular character Detective William Murdoch .
</item 15>

<item 16>
*Republic of Doyle* follows father-and-son private investigators Malachy “Mal” Doyle, 56, and Jake Doyle, who run Doyle and Doyle. Jake’s complicated romance
with Leslie Bennett, an intelligent, sharp-shooting Royal Newfoundland Constabulary inspector and occasional source of case information, grows stronger from
season four despite secrets from her past. In the series finale, Inspector Pickard shoots Leslie; while she is hospitalized, Jake learns she is pregnant with
twins. Season one introduces Jake’s
</item 16>

<item 17>
Republic of Doyle
Jump up ^ `` Republic of Doyle , Season 2 '' . Amazon.com . Retrieved 2017 - 10 - 04 . Jump up ^ `` REPUBLIC OF DOYLE - SEASON 1 Television Series Drama Comedy
'' . Beyondhomeentertainment.com.au . Retrieved 2012 - 11 - 09 . Jump up ^ `` REPUBLIC OF DOYLE - SEASON 2 Television Series Drama Comedy '' .
Beyondhomeentertainment.com.au . Retrieved 2012 - 11 - 09 . Jump up ^ `` Republic of Doyle '' . TVSA. 2010 - 08 - 01 . Retrieved 2010 - 08 - 01 . Jump up ^ ``
UKTV enters Republic of Doyle '' ( Press release ) . C21 Media . 2010 - 08 - 26 . Retrieved 2010 - 08 - 26 . Jump up ^ `` ABC2 Programming Airdate : Republic of
Doyle ( episode one ) '' . ABC Television Publicity. 2010 - 11 - 20 . Jump up ^ Newsome , Brad ( 6 January 2012 ) .
</item 17>

<item 18>
*Republic of Doyle* is a Canadian comedy-drama television series produced by Entertainment One and set in St. John’s, Newfoundland and Labrador. It features
Irish-Canadian culture and fictional characters of Irish descent, and ended in 2014.
</item 18>

<item 19>
Republic of Doyle
On September 6 , 2016 , eOne will release Republic of Doyle - The Complete Series on DVD in Canada . Acorn Media has released the first two seasons on DVD in
the USA . In Region 4 , Beyond Home Entertainment has released the first two seasons on DVD in Australia . DVD name Ep # Release dates Region 1 ( CAN ) Region 4
The Complete First Season 12 November 16 , 2010 May 4 , 2011 The Complete Second Season 13 July 19 , 2011 April 4 , 2012 The Complete Third Season 13 November
20 , 2012 TBA The Complete Fourth Season 13 October 1 , 2013 TBA The Complete Fifth Season 16 September 30 , 2014 TBA The Complete Sixth Season 10 April 21 ,
2015 TBA The Complete Series 77 September 6 ,
</item 19>

<item 20>
*Republic of Doyle* aired six seasons from January 2010 to December 2014, with 12–16 episodes per season. Season premieres drew 969,000 viewers in 2010, 1.038
million in 2011, 968,000 in 2012, and 802,000 in 2013; other ratings are unavailable. Michael Pacek and Mark O’Brien received 2011 award nominations, and
O’Brien was nominated again in 2014
</item 20>
=== END ITEM id=0683c2861e4375a1 ===

=== ITEM id=6a1cc0c31cac6227 ===
Gold sentences and facts:
Sentence 0: The Homestead Acts were several United States federal laws that gave an applicant ownership of land , typically called a `` homestead , '' at no cost . In all , more than 270 million acres of public land , or nearly 10 % of the total area of the U.S. , was given away free to 1.6 million homesteaders ; most of the homesteads were west of the Mississippi River .
  Fact 0.0: The Homestead Acts were several United States federal laws.
  Fact 0.1: The Homestead Acts gave an applicant ownership of land.
  Fact 0.2: The land given under the Homestead Acts is typically called a homestead.
  Fact 0.3: The land was given at no cost.
  Fact 0.4: More than 270 million acres of public land were given away free under the Homestead Acts.
  Fact 0.5: The 270 million acres of public land were nearly 10% of the total area of the U.S.
  Fact 0.6: The public land was given away free to 1.6 million homesteaders.
  Fact 0.7: Most of the homesteads were west of the Mississippi River.
Sentence 1: An extension of the Homestead Principle in law , the Homestead Acts were an expression of the `` Free Soil '' policy of Northerners who wanted individual farmers to own and operate their own farms , as opposed to Southern slave - owners who wanted to buy up large tracts of land and use slave labor , thereby shutting out free white men .
  Fact 1.0: The Homestead Acts were an extension of the Homestead Principle in law.
  Fact 1.1: The Homestead Acts were an expression of the 'Free Soil' policy of Northerners.
  Fact 1.2: Northerners with the Free Soil policy wanted individual farmers to own and operate their own farms.
  Fact 1.3: Southern slave-owners, as opposed to Northerners, wanted to buy up large tracts of land.
  Fact 1.4: Southern slave-owners wanted to use slave labor on large tracts of land.
  Fact 1.5: Southern slave-owners' land purchases would shut out free white men.

Retrieved items:
<item 1>
Homestead Acts
Any adult who had never taken up arms against the U.S. government could apply . Women and immigrants who had applied for citizenship were eligible . The 1866
Act explicitly included black Americans and encouraged them to participate , but rampant discrimination slowed black gains . Historian Michael Lanza argues that
while the 1866 law pack was not as beneficial as it might have been , it was part of the reason that by 1900 one fourth of all Southern black farmers owned
their own farms . Several additional laws were enacted in the latter half of the 19th and early 20th centuries . The Southern Homestead Act of 1866 sought to
address land ownership inequalities in the south during Reconstruction . The Timber Culture Act of 1873 granted land to a claimant who was required to plant
trees -- the tract could be added to an existing homestead claim and had no residency requirement . The Kinkaid Amendment of 1904 granted a full section ( 640
acres ) to new homesteaders settling in western Nebraska .
</item 1>

<item 2>
Homestead Acts
History ( edit ) Donation land claim Act of 1850 ( edit ) Main article : Donation Land Claim Act The Donation Land Claim Act allowed settlers to claim land in
the Oregon Territory , then including the modern states of Washington , Oregon , Idaho and parts of Wyoming . Settlers were able to claim 320 or 640 acres of
land for free between 1850 and 1854 , and then at a cost of $1.25 per acres until the law expired in 1855 . Homestead Act of 1862 ( edit ) Certificate of
homestead in Nebraska given under the Homestead Act , 1862 Wikisource has original text related to this article : Homestead Act ( 1862 ) The `` yeoman farmer ''
ideal of Jeffersonian democracy was still a powerful influence in American politics during the 1840 -- 1850s , with many politicians believing a homestead act
would help increase the number of `` virtuous yeomen '' .
</item 2>

<item 3>
Westward Expansion Trails
Westward expansion trails - wikipedia Westward expansion trails Jump to : navigation , search This article needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( March 2013 ) ( Learn how and when to
remove this template message ) In the American Old West , overland trails were popular means of travel used by pioneers and immigrants throughout the 19th
century and especially between 1830 and 1870 as an alternative to sea and railroad transport . These immigrants began to settle various regions of North America
west of the Great Plains as part of the mass overland migrations of the mid-19th century . Settlers emigrating from the eastern United States were spurred by
various motives , among them religious persecution , economic incentives , and the prospect of new wealth and new freedoms in what was then a largely unspoiled
and unregulated country . By the 1840s , several popular and well - established routes had been blazed through the continental interior to destinations in the
far west , including the Oregon Trail , California Trail , and Mormon Trail .
</item 3>

<item 4>
Westward Expansion Trails
During the twenty - five years 1841 -- 1866 , 250,000 to 650,000 people `` pulled up stakes , '' and headed west along these trails . About one - third
immigrated to Oregon , one - third to California and one - third to Utah , Colorado , and Montana . Although it is often stated that the Northern trails began
in certain cities on the Missouri River , emigrants following any of the three trails typically left from one of three `` jumping off '' points on the Missouri
's steamboat serviced river ports : Independence , Missouri or Saint Joseph , Missouri , or Council Bluffs , Iowa . ( Once known as Kanesville , Iowa until 1852
; after river dredging in the early 1850s , the latter town at the Missouri - Platte confluence became the most common departure point since it was close in
proximity to the River Platte -- along which the eastern trails ascend to South Pass above Fort Laramie. ) The trails from these cities ( and several others )
converged in the mostly empty flatlands of central Nebraska near present - day Kearney , in the vicinity of Fort Kearney .
</item 4>

<item 5>
Westward Expansion Trails
After the end of the Mexican -- American War in 1849 , vast new American conquests again enticed mass immigration . Legislation like the Donation Land Claim Act
and significant events like the California Gold Rush further lured colonists to travel overland to the west . Two major wagon - based transportation networks ,
one typically starting in Missouri and the other in the Mexican province of Santa Fe de Nuevo México , served the majority of migrants during the era of
westward expansion . Three of the Missouri - based routes -- the Oregon , Mormon , and California Trails -- were collectively known as the Emigrant Trails .
Historians have estimated at least 500,000 emigrants used these three trails between 1843 and 1869 , and despite growing competition from transcontinental
railroads , some use even continued into the early 20th century . The major southern routes were the Santa Fe Trail , the Southern Emigrant Trail , and the Old
Spanish Trail , as well as its wagon road successor the Mormon Road , a southern spur of the California Trail used in the winter that also made use of the
western half of the Old Spanish Trail .
</item 5>

<item 6>
Westward Expansion Trails
It was the only practical way for settlers in wagons without tools , livestock , or supplies to cross the mountains and usually thought critical to the
colonization of the American West . Some of the first to travel the Oregon Trail were Christian missionaries , members of the Methodist Episcopal Church who
established the Methodist Mission in 1834 . Even though they did n't make many converts , they were impressed by the short amount of time needed to reach the
Pacific Coast . Rumors about how the sun always shone there and wheat grew as tall as a man attracted American settlers . American settlers began following the
trail in 1841 , with the first recorded colonist wagon traingroup being the 1843 `` Great Migration '' of about 900 colonists , led by Marcus Whitman . The
Provisional Government of Oregon was established by such colonists in 1843 , generally limited to the Willamette Valley . The Oregon Treaty of 1846 divided the
Oregon Country between Great Britain and the United States , mostly along the 49th parallel . The Territory of Oregon was established shortly afterwards , in
1848 , and over 12,000 American settlers made the journey there during the decade .
</item 6>

<item 7>
Homestead Acts
The Free Soil Party of 1848 -- 52 , and the new Republican Party after 1854 , demanded that the new lands opening up in the west be made available to
independent farmers , rather than wealthy planters who would develop it with the use of slaves forcing the yeomen farmers onto marginal lands . Southern
Democrats had continually fought ( and defeated ) previous homestead law proposals , as they feared free land would attract European immigrants and poor
Southern whites to the west . After the South seceded and their delegates left Congress in 1861 , the Republicans and other supporters from the upper South
passed a homestead act . The intent of the first Homestead Act , passed in 1862 , was to liberalize the homesteading requirements of the Preemption Act of 1841
. Its leading advocates were Andrew Johnson , George Henry Evans and Horace Greeley . The homestead was an area of public land in the West ( usually 160 acres
or 65 ha ) granted to any US citizen willing to settle on and farm the land for at least five years .
</item 7>

<item 8>
Westward Expansion Trails
From their labors arose the State of Deseret , later to become the Utah Territory , and finally the State of Utah . The Mormon pioneers shared similar
experiences with others traveling west : the drudgery of walking hundreds of miles , suffocating dust , violent thunderstorms , mud , temperature extremes , bad
water , poor forage , sickness , and death . They recorded their experiences in journals , diaries , and letters . The Mormons , however , were a unique part of
this migration . Their move to the Valley of the Great Salt Lake was a response to their violent expulsion from Missouri and Illinois . As it was also motivated
by a desire to maintain a religious and cultural identity it was necessary to find an isolated area where they could permanently settle and practice their
religion in peace . Southern Emigrant Trail ( edit ) Main article : Southern Emigrant Trail The Southern Emigrant Trail was a major land route for immigration
into California from the eastern United States that followed the Santa Fe Trail to New Mexico during the California Gold Rush .
</item 8>

<item 9>
Homestead Acts
The federal government charged royalties for extraction of these resources from public lands . On the other hand , homesteading schemes were generally pointless
for land containing `` locatable minerals , '' such as gold and silver , which could be controlled through mining claims under the Mining Act of 1872 , for
which the federal government did not charge royalties . The government developed no systematic method to evaluate claims under the homestead acts . Land offices
relied on affidavits from witnesses that the claimant had lived on the land for the required period of time and made the required improvements . In practice ,
some of these witnesses were bribed or otherwise colluded with the claimant . Although not necessarily fraud , it was common practice for the eligible children
of a large family to claim nearby land as soon as possible . After a few generations , a family could build up a sizable estate . The homesteads were criticized
as too small for the environmental conditions on the Great Plains ; a homesteader using 19th - century animal - powered tilling and harvesting could not have
cultivated the 1500 acres later recommended for dry land farming .
</item 9>

<item 10>
Homestead Acts
Some scholars believe the acreage limits were reasonable when the act was written , but reveal that no one understood the physical conditions of the plains .
According to Hugh Nibley , much of the rain forest west of Portland , Oregon was acquired by the Oregon Lumber Company by illegal claims under the Act .
Nonetheless , in 1995 , a random survey of 178 members of the Economic History Association found that 70 percent of economists and 84 percent of economic
historians disagreed that `` Nineteenth - century U.S. land policy , which attempted to give away free land , probably represented a net drain on the productive
capacity of the country . '' Related Acts in other countries ( edit ) Canada ( edit ) Similar laws were passed in Canada : The Legislative Assembly of Ontario
passed The Free Grants and Homestead Act in 1868 , which introduced a conditional scheme to an existing free grant plan previously authorized by the Province of
Canada in The Public Lands Act of 1860 .
</item 10>
=== END ITEM id=6a1cc0c31cac6227 ===
