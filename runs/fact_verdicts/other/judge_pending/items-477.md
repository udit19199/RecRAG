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

=== ITEM id=b6c78b0d88711b49 ===
Gold sentences and facts:
Sentence 0: The time that has elapsed since the Camp David Accords has left no doubt as to their enormous ramifications on Middle Eastern politics . Most notably , the perception of Egypt within the Arab world changed . With the most powerful of the Arab militaries and a history of leadership in the Arab world under Nasser , Egypt had more leverage than any of the other Arab states to advance Arab interests . Egypt was subsequently suspended from the Arab League from 1979 until 1989 .
  Fact 0.0: Time has elapsed since the Camp David Accords.
  Fact 0.1: The passage of time has left no doubt about the enormous ramifications of the Camp David Accords on Middle Eastern politics.
  Fact 0.2: The perception of Egypt within the Arab world changed.
  Fact 0.3: The change in perception of Egypt was the most notable effect.
  Fact 0.4: Egypt had the most powerful of the Arab militaries.
  Fact 0.5: Egypt had a history of leadership in the Arab world under Nasser.
  Fact 0.6: Egypt had more leverage than any other Arab state to advance Arab interests.
  Fact 0.7: Egypt was subsequently suspended from the Arab League.
  Fact 0.8: Egypt's suspension from the Arab League lasted from 1979 until 1989.

Retrieved items:
<item 1>
The Camp David Accords (1978) were a major milestone in Arab–Israeli diplomacy, leading to the Egypt–Israel Peace Treaty of 1979. They included frameworks for
Middle East peace and an Egypt–Israel treaty, and are associated with U.S. President Jimmy Carter, Egyptian President Anwar Sadat, and Israeli Prime Minister
Menachem Begin. The material situates them among later peace efforts, including Madrid, Oslo, and the Israel–Jordan treaty, and lists historical references and
</item 1>

<item 2>
The Camp David Accords followed 14 months of diplomacy among Egypt, Israel, and the United States after Jimmy Carter became president. Carter’s goals included
Arab recognition of Israel, negotiated Israeli withdrawal from territories occupied in 1967 while ensuring Israel’s security, and an undivided Jerusalem. The
accords produced frameworks for Middle East peace and an Egyptian-Israeli treaty. Their Palestinian-territories framework was drafted without Palestinian
participation and condemned by the UN. Anwar Sadat and Menachem Begin
</item 2>

<item 3>
Camp David Accords
Begin initiative The key to an arrangement between Begin and Sadat took place on Sunday , 6 August 1978 , as a result of a telephone call made that morning to
the Israeli Prime Minister 's office by a United States citizen who had an `` idea for peace . '' The Prime Minister had not yet arrived at his office and the
caller spoke to Mr. Yechiel Kadishai , a Begin staff head . Kadishai said that `` no one was speaking with anyone and we expect a war in October . '' He also
told the caller that if any high level talks were to occur the caller could be assured that they would be using his approach . Begin arrived , was informed of
the plan , and contacted Sadat who agreed to the plan on that day . On the next day , Secretary of State Cyrus Vance traveled to the Middle East to obtain
firsthand confirmation of the agreement between Israel and Egypt . The following day , Tuesday , 8 August , the Camp David meeting was scheduled to take place
in exactly 4 weeks time ; on 5 September 1978 . The plan was that Israel agreed on 6 August to return the land to Egypt .
</item 3>

<item 4>
Camp David Accords
Accompanied by their capable negotiating teams and with their respective interests in mind , both leaders converged on Camp David for 13 days of tense and
dramatic negotiations from 5 to 17 September 1978 . By all accounts , Carter 's relentless drive to achieve peace and his reluctance to allow the two men to
leave without reaching an agreement are what played the decisive role in the success of the talks . Carter 's advisers insisted on the establishment of an
Egyptian - Israeli agreement which would lead to an eventual solution to the Palestine issue . They believed in a short , loose , and overt linkage between the
two countries amplified by the establishment of a coherent basis for a settlement . However , Carter felt they were not `` aiming high enough '' and was
interested in the establishment of a written `` land for peace '' agreement with Israel returning the Sinai Peninsula and West Bank . Numerous times both the
Egyptian and Israeli leaders wanted to scrap negotiations , only to be lured back into the process by personal appeals from Carter .
</item 4>

<item 5>
Camp David Accords
Lastly , the biggest consequence of all may be in the psychology of the participants of the Arab - Israeli conflict . The success of Begin , Sadat , and Carter
at Camp David demonstrated to other Arab states and entities that negotiations with Israel were possible -- that progress results only from sustained efforts at
communication and cooperation . Despite the disappointing conclusion of the 1993 Oslo Accords between the PLO and Israel , and even though the 1994 Israel --
Jordan peace treaty has not fully normalized relations with Israel , both of these significant developments had little chance of occurring without the precedent
set by Camp David . Public support Although most Israelis supported the Accords , the Israeli settler movement opposed them because Sadat would not agree to a
treaty in which Israel had any presence in the Sinai Peninsula at all , Israel had to withdraw from the entire Sinai Peninsula . Israeli settlers tried to
prevent the government from dismantling their settlements . In Israel , there is lasting support of the Camp David Peace Accords , which have become a national
consensus , supported by 85 % of Israelis according to a 2001 poll taken by the Jaffee Center for Strategic Studies ( Israel based ) .
</item 5>

<item 6>
The 1978 Camp David Accords comprised frameworks for Middle East peace and an Egypt–Israel treaty, which was signed in March 1979. Based on UN Security Council
Resolution 242, they proposed Palestinian self-government in the West Bank and Gaza, with “full autonomy” established within five years through negotiations
involving Israel, Egypt, Jordan, and Palestinian representatives. Israeli troop withdrawal would follow elections for a self-governing authority. The
framework’s terms were ambiguous; Jerusalem, Syria, Lebanon,
</item 6>

<item 7>
Camp David Accords
With the withdrawal , Israel also returned Egypt 's Abu - Rudeis oil fields in western Sinai , which contained long term , commercially productive wells . The
agreement also resulted in the United States committing to several billion dollars worth of annual subsidies to the governments of both Israel and Egypt ,
subsidies which continue to this day , and are given as a mixture of grants and aid packages committed to purchasing U.S. materiel . From 1979 ( the year of the
peace agreement ) to 1997 , Egypt received military aid of US $1.3 billion annually , which also helped modernize the Egyptian military . ( This is beyond
economic , humanitarian , and other aid , which has totaled more than US $25 billion . ) Eastern - supplied until 1979 , Egypt now received American weaponry
such as the M1A1 Abrams Tank , AH - 64 Apache gunship and the F - 16 fighter jet . In comparison , Israel has received $3 billion annually since 1985 in grants
and military aid packages . Consequences The time that has elapsed since the Camp David Accords has left no doubt as to their enormous ramifications on Middle
Eastern politics .
</item 7>

<item 8>
The Camp David Accords were two framework agreements signed by Egyptian President Anwar Sadat and Israeli Prime Minister Menachem Begin on September 17, 1978,
after 12 days of secret negotiations at Camp David. Witnessed by U.S. President Jimmy Carter and signed at the White House, they included a framework that led
to the 1979 Egypt–Israel peace treaty.
</item 8>

<item 9>
Camp David Accords
According to The Continuum Political Encyclopedia of the Middle East : The normalization of relations ( between Israel and Egypt ) went into effect in January
1980 . Ambassadors were exchanged in February . The boycott laws were repealed by Egypt 's National Assembly the same month , and some trade began to develop ,
albeit less than Israel had hoped for . In March 1980 regular airline flights were inaugurated . Egypt also began supplying Israel with crude oil `` . According
to Kenneth Stein in Heroic Diplomacy : Sadat , Kissinger , Carter , Begin , and the Quest for Arab -- Israeli Peace : The Accords were another interim agreement
or step , but negotiations that flowed from the Accords slowed for several reasons . These included an inability to bring the Jordanians into the discussions ;
the controversy over settlements ; the inconclusive nature of the subsequent autonomy talks ; domestic opposition sustained by both Begin and Sadat and , in
Sadat 's case , ostracism and anger from the Arab world ; the emergence of a what became a cold peace between Egypt and Israel ; and changes in foreign policy
priorities including discontinuity in personnel committed to sustaining the negotiating process ( . )
</item 9>

<item 10>
Camp David Accords
Problems playing this file ? See media help . The Camp David Accords comprise two separate agreements : `` A Framework for Peace in the Middle East '' and `` A
Framework for the Conclusion of a Peace Treaty between Egypt and Israel '' , the second leading towards the Israel - Egypt Peace Treaty signed in March 1979 .
The agreements and the peace treaty were both accompanied by `` side - letters '' of understanding between Egypt and the U.S. and Israel and the U.S. Framework
for peace in the Middle East The preamble of the `` Framework for Peace in the Middle East '' starts with the basis of a peaceful settlement of the Arab --
Israeli conflict : The agreed basis for a peaceful settlement of the conflict between Israel and its neighbors is United Nations Security Council Resolution 242
, in all its parts . The framework itself consists of 3 parts . The first part of the framework was to establish an autonomous self - governing authority in the
West Bank and the Gaza strip and to fully implement Resolution 242 . The Accords recognized the `` legitimate rights of the Palestinian people '' , a process
was to be implemented guaranteeing the full autonomy of the people within a period of five years .
</item 10>

<item 11>
Camp David Accords
Meir Rosenne and Aharon Barak . Furthermore , the absence of the media contributed to the Accord 's successes : there were no possibilities provided to either
leader to reassure his political body or be driven to conclusions by members of his opposition . An eventual scrap of negotiations by either leader would have
proven disastrous , resulting in taking the blame for the summit 's failure as well as a disassociation from the White House . Ultimately , neither Begin nor
Sadat was willing to risk those eventualities . Both of them had invested enormous amounts of political capital and time to reach an agreement . Partial
agreements Egyptian President Anwar Sadat and Israeli Prime Minister Menachem Begin acknowledge applause during a joint session of Congress in Washington , D.C.
, during which President Jimmy Carter announced the results of the Camp David Accords , 18 September 1978 . `` Remarks on the Signing of the Camp David Accords
'' Play media Jimmy Carter , seated with Egyptian President Anwar Sadat and Israeli Prime Minister Menachem Begin , makes statements at a Joint session of the
United States Congress following the Camp David Accords . Problems playing this file ? See media help .
</item 11>

<item 12>
From September 5–17, 1978, Egyptian President Anwar Sadat and Israeli Prime Minister Menachem Begin negotiated at Camp David. President Jimmy Carter’s
persistent mediation—sometimes appealing personally to the leaders and extending talks through an apparent impasse—was decisive. Disputes centered on Israeli
settlements in Sinai and the West Bank’s status; Carter sought a written land-for-peace framework. Skilled negotiating teams, private talks without media
pressure, and the leaders’ substantial political investment helped
</item 12>

<item 13>
Camp David Accords
Camp David Accords - wikipedia Camp David Accords Jump to : navigation , search Camp David Accords Framework for Peace in the Middle East and Framework for the
Conclusion of a Peace Treaty between Egypt and Israel Celebrating the signing of the Camp David Accords : Menachem Begin , Jimmy Carter , Anwar Sadat Type
Bilateral treaty Signed 17 September 1978 ( 1978 - 09 - 17 ) Location Washington , DC , United States Original signatories Egypt Israel Signatories Menachem
Begin ( Prime Minister of Israel ) Anwar Sadat ( President of Egypt ) Jimmy Carter ( President of the United States ) Ratifiers Egypt Israel Language English
French The Camp David Accords were signed by Egyptian President Anwar Sadat and Israeli Prime Minister Menachem Begin on 17 September 1978 , following twelve
days of secret negotiations at Camp David . The two framework agreements were signed at the White House , and were witnessed by United States President Jimmy
Carter . The second of these frameworks ( A Framework for the Conclusion of a Peace Treaty between Egypt and Israel ) led directly to the 1979 Egypt -- Israel
Peace Treaty .
</item 13>

<item 14>
Camp David Accords
Hussein consequently felt diplomatically snubbed . One of Carter 's regrets was allowing Sadat to claim that he could speak for Hussein if Jordan refused to
join the talks , but by then the damage was done to the Jordanians . United States President Jimmy Carter greeting Egyptian President Anwar Sadat at the White
House shortly after the Camp David Accords went into effect , 8 April 1980 . The Camp David Accords also prompted the disintegration of a united Arab front in
opposition to Israel . Egypt 's realignment created a power vacuum that Saddam Hussein of Iraq , at one time only a secondary power , hoped to fill . Because of
the vague language concerning the implementation of Resolution 242 , the Palestinian problem became the primary issue in the Arab -- Israeli conflict
immediately following the Camp David Accords ( and , arguably , until today ) . Many of the Arab nations blamed Egypt for not putting enough pressure on Israel
to deal with the Palestinian problem in a way that would be satisfactory to them . Syria also informed Egypt that it would not reconcile with the nation unless
it abandoned the peace agreement with Israel .
</item 14>

<item 15>
Camp David Accords
1 Key points of the West Bank and Gaza section 3.1. 2 UN Rejection of the Middle East Framework 3.2 Framework Peace Treaty Egypt and Israel 4 Consequences 5
Public support 6 Criticism of the Accords 7 Assassination of Anwar Sadat 8 Arab -- Israeli peace diplomacy and treaties 9 See also 10 References 11 Further
reading 12 External links Preceding diplomacy Carter initiative Carter 's and Secretary of State Cyrus Vance 's exploratory meetings gave a basic plan for
reinvigorating the peace process based on a Geneva Peace Conference and had presented three main objectives for Arab -- Israeli peace : Arab recognition of
Israel 's right to exist in peace , Israel 's withdrawal from occupied territories gained in the Six - Day War through negotiating efforts with neighboring Arab
nations to ensure that Israel 's security would not be threatened and securing an undivided Jerusalem . The Camp David Accords were the result of 14 months of
diplomatic efforts by Egypt , Israel , and the United States that began after Jimmy Carter became President .
</item 15>

<item 16>
Camp David Accords
The issues of Israeli settlement withdrawal from the Sinai and the status of the West Bank created what seemed to be an impasse . In response , Carter had the
choice of trying to salvage the agreement by conceding the issue of the West Bank to Begin , while advocating Sadat 's less controversial position on the
removal of all settlements from the Sinai Peninsula . Or he could have refused to continue the talks , reported the reasons for their failure , and allowed
Begin to bear the brunt of the blame . Carter chose to continue and for three more days negotiated . During this time , Carter even took the two leaders to the
nearby Gettysburg National Military Park in the hopes of using the American Civil War as a simile to their own struggle . Consequently , the 13 days marking the
Camp David Accords were considered a success . Partly due to Carter 's determination in obtaining an Israeli - Egyptian agreement , a full two - week pledge to
a singular international problem . Additionally , Carter was beneficiary to a fully pledged American foreign team . Likewise , the Israeli delegation had a
stable of excellent talent in Ministers Dayan and Weizman and legal experts Dr.
</item 16>

<item 17>
Camp David Accords
Most notably , the perception of Egypt within the Arab world changed . With the most powerful of the Arab militaries and a history of leadership in the Arab
world under Nasser , Egypt had more leverage than any of the other Arab states to advance Arab interests . Egypt was subsequently suspended from the Arab League
from 1979 until 1989 . When the Camp David accords were signed , Jordan 's King Hussein saw it as a slap to the face when Sadat volunteered Jordan 's
participation in deciding how functional autonomy would work . More specifically , Sadat effectively said that Jordan would have a role in how the West Bank
would be administered . Like the Rabat Summit Resolution , the Camp David Accords circumscribed Jordan 's objective to reassert its control over the West Bank .
Focusing as it did on Egypt , the Carter administration accepted Sadat 's claim that he could deliver Hussein . However , with Arab world opposition building
against Sadat , Jordan could not risk accepting the Accords without the support from powerful Arab neighbours , like Iraq , Saudi Arabia , and Syria . Hussein
consequently felt diplomatically snubbed .
</item 17>

<item 18>
Camp David Accords
On 12 December , in Resolution 34 / 65 B , she rejected more specific parts of the Camp David Accords and similar agreements , which were not in accordance with
mentioned requirements . All such partial agreements and separate treaties were strongly condemned . The part of the Camp David accords regarding the
Palestinian future and all similar ones were declared invalid . Framework peace treaty Egypt and Israel The second framework outlined a basis for the peace
treaty six months later , in particular deciding the future of the Sinai peninsula . Israel agreed to withdraw its armed forces from the Sinai , evacuate its
4,500 civilian inhabitants , and restore it to Egypt in return for normal diplomatic relations with Egypt , guarantees of freedom of passage through the Suez
Canal and other nearby waterways ( such as the Straits of Tiran ) , and a restriction on the forces Egypt could place on the Sinai peninsula , especially within
20 -- 40 km from Israel . This process would take three years to complete . Israel also agreed to limit its forces a smaller distance ( 3 km ) from the Egyptian
border , and to guarantee free passage between Egypt and Jordan .
</item 18>

<item 19>
Camp David Accords
The efforts initially focused on a comprehensive resolution of disputes between Israel and the Arab countries , gradually evolving into a search for a bilateral
agreement between Israel and Egypt . Upon assuming office on January 20 , 1977 , President Carter moved to rejuvenate the Middle East peace process that had
stalled throughout the 1976 presidential campaign in the United States . Following the advice of a Brookings Institution report , Carter opted to replace the
incremental , bilateral peace talks which had characterized Henry Kissinger 's shuttle diplomacy following the 1973 Yom Kippur War with a comprehensive ,
multilateral approach . The Yom Kippur War further complicated efforts to achieve the objectives written in United Nations Security Council Resolution 242 .
Israel 's Prime Minister Yitzhak Rabin and his successor , Menachem Begin , were both skeptical of an international conference . While Begin , who took office
in May 1977 , officially favored the reconvening of the conference , perhaps even more vocally than Rabin , and even accepted the Palestinian presence , in
actuality the Israelis and the Egyptians were secretly formulating a framework for bilateral talks .
</item 19>

<item 20>
Camp David showed Arab states that sustained negotiation with Israel could produce progress, helping pave the way for the Oslo Accords and Israel–Jordan treaty.
About 85% of Israelis supported the agreement, though settlers opposed evacuating Sinai and some Israelis judged the loss of its land, oil, tourism, and homes
too costly. The treaty gave Israel a peaceful Egyptian border, reduced military alert needs, and brought U.S. aid, but relations were often viewed as a “cold
peace.”
</item 20>
=== END ITEM id=b6c78b0d88711b49 ===

=== ITEM id=ae5abae1594d7e00 ===
Gold sentences and facts:
Sentence 0: As a technique for drawing , the closest predecesor to the pencil was Silverpoint until in 1565 ( some sources say as early as 1500 ) , a large deposit of graphite was discovered on the approach to Grey Knotts from the hamlet of Seathwaite in Borrowdale parish , Cumbria , England . This particular deposit of graphite was extremely pure and solid , and it could easily be sawn into sticks . It remains the only large - scale deposit of graphite ever found in this solid form . Chemistry was in its infancy and the substance was thought to be a form of lead . Consequently , it was called plumbago ( Latin for `` lead ore '' ) . Because the pencil core is still referred to as `` lead '' , or a `` lead '' , many people have the misconception that the graphite in the pencil is lead , and the black core of pencils is still referred to as lead , even though it never contained the element lead . The words for pencil in German ( bleistift ) , Irish ( peann luaidhe ) , Arabic ( قلم رصاص qalam raṣāṣ ) , and some other languages literally mean lead pen .
  Fact 0.0: Before the pencil, the closest predecessor as a drawing technique was Silverpoint, until 1565 (some sources say as early as 1500).
  Fact 0.1: A large deposit of graphite was discovered on the approach to Grey Knotts from the hamlet of Seathwaite.
  Fact 0.2: The Grey Knotts graphite deposit is in Borrowdale parish, Cumbria, England.
  Fact 0.3: The graphite deposit at Grey Knotts was extremely pure and solid.
  Fact 0.4: The graphite deposit at Grey Knotts could easily be sawn into sticks.
  Fact 0.5: The Grey Knotts graphite deposit remains the only large-scale deposit of graphite ever found in this solid form.
  Fact 0.6: Chemistry was in its infancy when the graphite was found.
  Fact 0.7: The substance was thought to be a form of lead.
  Fact 0.8: The substance was called plumbago, Latin for 'lead ore'.
  Fact 0.9: The pencil core is still referred to as 'lead' or 'a lead'.
  Fact 0.10: Many people have the misconception that the graphite in the pencil is lead.
  Fact 0.11: The black core of pencils is still referred to as lead.
  Fact 0.12: The black core of pencils never contained the element lead.
  Fact 0.13: The German word for pencil, bleistift, literally means lead pen.
  Fact 0.14: The Irish word for pencil, peann luaidhe, literally means lead pen.
  Fact 0.15: The Arabic word for pencil, قلم رصاص (qalam raṣāṣ), literally means lead pen.
  Fact 0.16: Some other languages also use words for pencil that literally mean lead pen.

Retrieved items:
<item 1>
Pencil
Manufacture The lead of the pencil is a mix of finely ground graphite and clay powders . Before the two substances are mixed , they are separately cleaned of
foreign matter and dried in a manner that creates large square cakes . Once the cakes have fully dried , the graphite and the clay squares are mixed together
using water . The amount of clay content added to the graphite depends on the intended pencil hardness ( lower proportions of clay makes the core softer ) , and
the amount of time spent on grinding the mixture determines the quality of the lead . The mixture is then shaped into long spaghetti - like strings ,
straightened , dried , cut , and then tempered in a kiln . The resulting strings are dipped in oil or molten wax , which seeps into the tiny holes of the
material and allows for the smooth writing ability of the pencil . A juniper or incense - cedar plank with several long parallel grooves is cut to fashion a ``
slat , '' and the graphite / clay strings are inserted into the grooves . Another grooved plank is glued on top , and the whole assembly is then cut into
individual pencils , which are then varnished or painted .
</item 1>

<item 2>
Pencil
Retrieved 23 July 2009 . Jump up ^ `` Pencils , paint and pottery can give you lead poisoning '' . Life . 73 ( 1 ) : 46 . 7 July 1972 . Jump up ^ `` The HB
Graphite Grading Scale '' . Pencils.com . Archived from the original on 21 March 2012 . Retrieved 14 March 2012 . Jump up ^ Petroski , 1990 , `` Appendix A Jump
up ^ `` Staedtler Pencil , video '' . Archived from the original on 21 January 2013 . Retrieved 23 July 2009 . Staedtler.com Jump up ^ Petroski , 1990 Jump up ^
`` Derwent Manufacturing Process '' . Pencils.co.uk . Archived from the original on 17 May 2013 . Retrieved 23 July 2009 . Jump up ^ `` Archived copy '' .
Archived from the original on 6 February 2017 . Retrieved 5 February 2017 .
</item 2>

<item 3>
Pencil
For those who `` did not feel comfortable using a stub , pencil extenders were sold . These devices function something like a porte - crayon ... the pencil stub
can be inserted into the end of a shaft ... Extenders were especially common among engineers and draftsmen , whose favorite pencils were priced dearly . The use
of an extender also has the advantage that the pencil does not appreciably change its heft as it wears down . '' Artists currently use extenders to maximize the
use of their colored pencils . Types By marking material Coloured pencils Promotional pencils Graphite pencils These are the most common types of pencil , and
are encased in wood . They are made of a mixture of clay and graphite and their darkness varies from light grey to black . Their composition allows for the
smoothest strokes . Solid graphite pencils These are solid sticks of graphite and clay composite ( as found in a ' graphite pencil ' ) , about the diameter of a
common pencil , which have no casing other than a wrapper or label . They are often called `` woodless '' pencils .
</item 3>

<item 4>
Pencil
Their concept involved the hollowing out of a stick of juniper wood . Shortly thereafter , a superior technique was discovered : two wooden halves were carved ,
a graphite stick inserted , and the halves then glued together -- essentially the same method in use to this day . New pencils from graphite powder , and
graphite and clay The first attempt to manufacture graphite sticks from powdered graphite was in Nuremberg , Germany , in 1662 . It used a mixture of graphite ,
sulphur , and antimony . English and German pencils were not available to the French during the Napoleonic Wars ; France , under naval blockade imposed by Great
Britain , was unable to import the pure graphite sticks from the British Grey Knotts mines -- the only known source in the world . France was also unable to
import the inferior German graphite pencil substitute . It took the efforts of an officer in Napoleon 's army to change this . In 1795 , Nicolas - Jacques Conté
discovered a method of mixing powdered graphite with clay and forming the mixture into rods that were then fired in a kiln . By varying the ratio of graphite to
clay , the hardness of the graphite rod could also be varied .
</item 4>

<item 5>
Pencil
Contents ( hide ) 1 History 1.1 Camel 's hair pencil 1.2 Discovery of graphite deposit 1.3 Wood holders added 1.4 New pencils from graphite powder , and
graphite and clay 1.5 The pencil in America 1.6 Eraser attached 1.7 Pencil extenders 2 Types 2.1 By marking material 2.2 By use 2.3 By shape 2.4 By size 2.5 By
manufacture 3 Health 4 Manufacture 5 Grading and classification 5.1 Pencil hardness test 6 External colour and shape of pencils 7 Notable pencil users 8
Manufacturers 9 See also 10 References 11 Bibliography 12 Further reading 13 External links History Old Soviet colored pencils with box ( circa 1959 ) Camel 's
hair pencil Pencil , from Old French pincel , from Latin penicillus a `` little tail '' ( see penis ; pincellus is Latin from the post-classical period )
originally referred to an artist 's fine brush of camel hair , also used for writing before modern lead or chalk pencils .
</item 5>

<item 6>
Pencil
`` Comma Queen : On `` Impact '' '' ( Video ) . The New Yorker . Condé Nast . p. 2 : 35 . Archived from the original on 5 June 2016 . Retrieved 14 May 2016 .
Jump up ^ Koh - i - noor Catalog : Graphite Pencis , koh-i-noor.cz Jump up ^ コード 表 , mpuni.co.jp ( Japanese ) Jump up ^ `` Derwent Graphic '' . Pencils.co.uk .
Archived from the original on 19 June 2009 . Retrieved 23 July 2009 . Jump up ^ Staedtler Mars Lumograph Pencils Archived 11 September 2007 at the Wayback
Machine ... Staedtler.com . Retrieved 5 April 2014 . Jump up ^ Conté used integer numbers that started at 1 , with higher numbers indicating softer leads ,
while Thoreau used higher numbers to designate harder leads ( Petroski , 1990 , p. 157 ) .
</item 6>

<item 7>
Pencil
p. 419 . Archived from the original on 17 January 2018 . Jump up ^ Steven S. Zumdahl & Susan A. Zumdahl ( 2008 ) . `` No lead pencils '' . Chemistry . Belmont ,
CA : Cengage Learning . p. 343 . ISBN 0 - 547 - 12532 - 1 . Jump up ^ Martin and Jean Norgate , Geography Department , Portsmouth University ( 2008 ) . `` Old
Cumbria Gazetteer , black lead mine , Seathwaite '' . Archived from the original on 7 January 2009 . Retrieved 19 May 2008 . CS1 maint : Multiple names :
authors list ( link ) Jump up ^ Alfred Wainwright ( 2005 ) . A Pictorial Guide to the Lakeland Fells , Western Fells . ISBN 0 - 7112 - 2460 - 9 . Jump up ^ ``
Graphite from the Plumbago Mine , Borrowdale , England '' . Department of Physics at Michigan Technological University .
</item 7>

<item 8>
Pencil
for a description of the test . Unfortunately the hardness of pencils is not standardised . For this reason the standard specifies various brands of pencils
that are to be used in this test . Jump up ^ Mac Simmons ( April 2000 ) . `` The Pencil Hardness Test '' . Woodwork : 76 . Archived from the original on 28
September 2007 . Retrieved 13 September 2007 . Jump up ^ 75 % of the 2.8 billion pencils made in the US are painted yellow ( Steve Ritter `` Pencils & Pencil
Lead '' , Chemical & Engineering News , Volume 79 , Number 42 page 35 , 15 October 2001 ) . Pubs.acs.org Jump up ^ Petroski , 1990 , pp. 162 -- 163 Jump up ^
Eagle Pencil Company applied for the trademark Mirado in 1947 ( US Trademark 71515261 ) . It is common belief that this was an attempt to disassociate the
pencil brand from Japan , as one of the meanings of Mikado is emperor of Japan .
</item 8>

<item 9>
Pencil
Pencil - wikipedia Pencil Jump to : navigation , search This article is about the writing implement . For other uses , see Pencil ( disambiguation ) . HB
graphite pencils Coloured pencils ( Caran d'Ache ) A pencil is a writing implement or art medium constructed of a narrow , solid pigment core inside a
protective casing which prevents the core from being broken and / or from leaving marks on the user 's hand during use . Pencils create marks by physical
abrasion , leaving behind a trail of solid core material that adheres to a sheet of paper or other surface . They are distinct from pens , which instead
disperse a trail of liquid or gel ink that stains the light colour of the paper by absorption . Most pencil cores are made of graphite mixed with a clay binder
which leaves grey or black marks that can be easily erased . Graphite pencils are used for both writing and drawing and result in durable markings : though
writing is easily removable with an eraser , it is otherwise resistant to moisture , most chemicals , ultraviolet radiation , and natural aging . Other types of
pencil core are less widely used , such as charcoal pencils , which are mainly used by artists for drawing and sketching .
</item 9>

<item 10>
Pencil
This method of manufacture , which had been earlier discovered by the Austrian Joseph Hardtmuth , the founder of the Koh - I - Noor in 1790 , remains in use .
In 1802 , the production of graphite leads from graphite and clay was patented by the Koh - I - Noor company in Vienna . In England , pencils continued to be
made from whole sawn graphite . Henry Bessemer 's first successful invention ( 1838 ) was a method of compressing graphite powder into solid graphite thus
allowing the waste from sawing to be reused . The pencil in america Pencil , perhaps made by Henry David Thoreau , in the Concord Museum Pencil manufacturing .
The top sequence shows the old method that required pieces of graphite to be cut to size ; the lower sequence is the new , current method using rods of graphite
and clay . American colonists imported pencils from Europe until after the American Revolution . Benjamin Franklin advertised pencils for sale in his
Pennsylvania Gazette in 1729 , and George Washington used a three - inch pencil when he surveyed the Ohio Territory in 1762 .
</item 10>

<item 11>
Pencil
Consequently , it was called plumbago ( Latin for `` lead ore '' ) . Because the pencil core is still referred to as `` lead '' , or a `` lead '' , many people
have the misconception that the graphite in the pencil is lead , and the black core of pencils is still referred to as lead , even though it never contained the
element lead . The words for pencil in German ( bleistift ) , Irish ( peann luaidhe ) , Arabic ( قلم رصاص qalam raṣāṣ ) , and some other languages literally
mean lead pen . The value of graphite would soon be realised to be enormous , mainly because it could be used to line the moulds for cannonballs ; the mines
were taken over by the Crown and were guarded . When sufficient stores of graphite had been accumulated , the mines were flooded to prevent theft until more was
required . The usefulness of graphite for pencils was discovered as well , but graphite for pencils had to be smuggled . The news of the usefulness of these
early pencils spread far and wide , attracting the attention of artists all over the known world . Because graphite is soft , it requires some form of
encasement .
</item 11>

<item 12>
Pencil
Because graphite is soft , it requires some form of encasement . Graphite sticks were initially wrapped in string or sheepskin for stability . England would
enjoy a monopoly on the production of pencils until a method of reconstituting the graphite powder was found in 1662 in Italy . However , the distinctively
square English pencils continued to be made with sticks cut from natural graphite into the 1860s . The town of Keswick , near the original findings of block
graphite , still manufactures pencils , the factory also being the location of the Cumberland Pencil Museum . The meaning of `` graphite writing implement ''
apparently evolved late in the 16th century . Wood holders added Palomino Blackwing 602 pencils Around 1560 , an Italian couple named Simonio and Lyndiana
Bernacotti made what are likely the first blueprints for the modern , wood - encased carpentry pencil . Their version was a flat , oval , more compact type of
pencil . Their concept involved the hollowing out of a stick of juniper wood .
</item 12>

<item 13>
Pencil
Though the archetypal pencil was an artist 's brush , the stylus , a thin metal stick used for scratching in papyrus or wax tablets , was used extensively by
the Romans and for palm - leaf manuscripts . Discovery of graphite deposit As a technique for drawing , the closest predecesor to the pencil was Silverpoint
until in 1565 ( some sources say as early as 1500 ) , a large deposit of graphite was discovered on the approach to Grey Knotts from the hamlet of Seathwaite in
Borrowdale parish , Cumbria , England . This particular deposit of graphite was extremely pure and solid , and it could easily be sawn into sticks . It remains
the only large - scale deposit of graphite ever found in this solid form . Chemistry was in its infancy and the substance was thought to be a form of lead .
Consequently , it was called plumbago ( Latin for `` lead ore '' ) .
</item 13>

<item 14>
Pencil
They are often called `` woodless '' pencils . They are used primarily for art purposes as the lack of casing allows for covering larger spaces more easily ,
creating different effects , and providing greater economy as the entirety of the pencil is used . They are available in the same darkness range as wood -
encased graphite pencils . Liquid graphite pencils These are pencils that write like pens . The technology was first invented in 1955 by Scripto and Parker Pens
. Scripto 's liquid graphite formula came out about three months before Parker 's liquid lead formula . To avoid a lengthy patent fight the two companies agreed
to share their formulas . Charcoal pencils Are made of charcoal and provide fuller blacks than graphite pencils , but tend to smudge easily and are more
abrasive than graphite . Sepia - toned and white pencils are also available for duotone techniques . Carbon pencils They generally are made of a mixture of clay
and lamp black , but are sometimes blended with charcoal or graphite depending on the darkness and manufacturer . They produce a fuller black than graphite
pencils , but are smoother than charcoal . Coloured pencils , or pencil crayons These have wax - like cores with pigment and other fillers .
</item 14>

<item 15>
Pencil
Many pencils feature an eraser on the top and so the process is usually still considered incomplete at this point . Each pencil has a shoulder cut on one end of
the pencil to allow for a metal ferrule to be secured onto the wood . A rubber plug is then inserted into the ferrule for a functioning eraser on the end of the
pencil . Grading and classification Two graphite pencils . Both are labelled `` HB '' , but the numeric label differs between `` 2 '' and `` 21 / 2 '' A grading
chart ranging from 9B to 9H Graphite pencils are made of a mixture of clay and graphite and their darkness varies from light grey to black : the more clay the
harder the pencil . There is a wide range of grades available , mainly for artists who are interested in creating a full range of tones from light grey to black
. Engineers prefer harder pencils which allow for a greater control in the shape of the lead . Manufacturers distinguish their pencils by grading them , but
there is no common standard . Two pencils of the same grade but different manufacturers will not necessarily make a mark of identical tone nor have the same
hardness .
</item 15>

<item 16>
Pencil
Archived from the original on 5 March 2016 . Retrieved 5 October 2015 . Jump up ^ Bennett , Howard J. ( 26 November 2014 ) . `` Ever wondered about the lead in
pencils ? '' . The Washington Post . ISSN 0190 - 8286 . Archived from the original on 6 November 2015 . Retrieved 5 October 2015 . Jump up ^ `` Pencil
swallowing : MedlinePlus Medical Encyclopedia '' . www.nlm.nih.gov . Archived from the original on 6 October 2015 . Retrieved 5 October 2015 . Jump up ^ ``
graphite pencils The Weekend Historian '' . umeshmadan.wordpress.com . Archived from the original on 7 October 2015 . Retrieved 5 October 2015 . Jump up ^ ``
Origins of the Pencil ( Circa 1500 -- 1565 ) : HistoryofInformation.com '' . www.historyofinformation.com . Retrieved 2016 - 10 - 29 .
</item 16>

<item 17>
Pencil
Coloured pencils are sometimes used by teachers or editors to correct submitted texts , but are typically regarded as art supplies , especially those with waxy
core binders that tend to smear on paper instead of erasing . Grease pencils have a softer , crayon - like waxy core that can leave marks on smooth surfaces
such as glass or porcelain . The most common type of pencil casing is of thin wood , usually hexagonal in section but sometimes cylindrical , permanently bonded
to the core . Similar permanent casings may be constructed of other materials such as plastic or paper . To use the pencil , the casing must be carved or peeled
off to expose the working end of the core as a sharp point . Mechanical pencils have more elaborate casings which are not permanently bonded to the core .
Instead , the casing supports a separate , mobile piece of pigment core that can be extended or retracted through the casing tip as needed ; these pencil
casings can be re-loaded with a new core ( usually graphite ) when necessary .
</item 17>

<item 18>
Pencil
Archived from the original on 28 July 2014 . Retrieved 23 July 2009 . Jump up ^ World 's largest pencil Archived 29 December 2008 at the Wayback Machine ... The
Pencil Pages . Jump up ^ World 's largest pencil unveiled in New York Archived 17 May 2017 at the Wayback Machine ... Sri Chinmoy News . Jump up ^ World 's
largest pencil Archived 5 January 2009 at the Wayback Machine . ( video ) . Metacafe.com . Jump up ^ Harold Grossman . US Patent 3,360,489 , issued 26 December
1967 Jump up ^ For information about this invention see the writeup on ADL Chronicles The Epcon Plastic Pencil Archived 8 July 2011 at the Wayback Machine. ,
adlittlechronicles.blogspot.com . Jump up ^ `` Graphite -- Identification , toxicity , use , water pollution potential , ecological toxicity , and regulatory
information '' . Pesticideinfo.org . Archived from the original on 18 June 2009 . Retrieved 23 July 2009 .
</item 18>

<item 19>
Pencil
Over 14 billion pencils are manufactured worldwide annually . Less popular alternatives to cedar include basswood and alder . In Southeast Asia the wood
Jelutong may be used to create pencils ( though the use of this rainforest species is controversial ) . Environmentalists prefer the use of Pulai -- another
wood native to the region and used in pencil manufacturing . Eraser attached Attached eraser on the left ; Pencil lead on the right On 30 March 1858 , Hymen
Lipman received the first patent for attaching an eraser to the end of a pencil . In 1862 , Lipman sold his patent to Joseph Reckendorfer for $100,000 , who
went on to sue pencil manufacturer Faber - Castell for infringement . In 1875 , the Supreme Court of the US ruled against Reckendorfer declaring the patent
invalid . Pencil extenders Main article : Pencil extender Historian Henry Petroski notes that while ever more efficient means of mass production of pencils has
driven the replacement cost of a pencil down , before this people would continue to use even the stub of a pencil .
</item 19>

<item 20>
Pencil
Joseph Dixon , an inventor and entrepreneur involved with the Tantiusques granite mine in Sturbridge , Massachusetts , developed a means to mass - produce
pencils . By 1870 , The Joseph Dixon Crucible Company was the world 's largest dealer and consumer of graphite and later became the contemporary Dixon
Ticonderoga pencil and art supplies company . By the end of the 19th century , over 240,000 pencils were used each day in the US . The favoured timber for
pencils was Red Cedar as it was aromatic and did not splinter when sharpened . In the early 20th century supplies of Red Cedar were dwindling so that pencil
manufacturers were forced to recycle the wood from cedar fences and barns to maintain supply . One effect of this was that `` during World War II rotary pencil
sharpeners were outlawed in Britain because they wasted so much scarce lead and wood , and pencils had to be sharpened in the more conservative manner -- with
knives . '' It was soon discovered that Incense cedar , when dyed and perfumed to resemble Red Cedar , was a suitable alternative and most pencils today are
made from this timber which is grown in managed forests .
</item 20>
=== END ITEM id=ae5abae1594d7e00 ===

=== ITEM id=40989f7e732be71f ===
Gold sentences and facts:
Sentence 0: "Grow Some Funk of Your Own" is a song by Elton John.
  Fact 0.0: 'Grow Some Funk of Your Own' is a song by Elton John.
Sentence 1: Sir Elton Hercules John, (born Reginald Kenneth Dwight; 25 March 1947), is an English singer, pianist, and composer.
  Fact 1.0: Sir Elton Hercules John was born Reginald Kenneth Dwight.
  Fact 1.1: Sir Elton Hercules John was born on 25 March 1947.
  Fact 1.2: Sir Elton Hercules John is an English singer.
  Fact 1.3: Sir Elton Hercules John is an English pianist.
  Fact 1.4: Sir Elton Hercules John is an English composer.
Sentence 2:  John owned Watford Football Club from 1976 to 1987, and 1997 to 2002.
  Fact 2.0: Elton John owned Watford Football Club from 1976 to 1987.
  Fact 2.1: Elton John owned Watford Football Club from 1997 to 2002.

Retrieved items:
<item 1>
The entries describe sports teams, venues, parks, and communities: Seattle Sounders FC 2, a Sounders reserve team founded in 2014; Charlotte Hornets; London
Skolars; Sacramento Republic FC, 2014 USL champions seeking MLS expansion; and several baseball, racing, and pipe-band organizations. Facilities include
Boston’s TD Garden, Braves Field site, and Camden Yards complex; BYU’s Smith Fieldhouse; Campeche’s Estadio Nelson Barrera; and Sacramento’s Papa
</item 1>

<item 2>
Wood Green Town F.C.
Wood Green Town Football Club was a football club based in Tottenham in the London Borough of Haringey, England.

 Formed in 1911 as a breakaway from Tufnell Park, they merged with Edmonton (a descendent of Tufnell Park) in 1973 to form Edmonton & Haringey.

 During their history the club were known as Tufnell Spartans, Wood Green, Wood Green Town and Haringey Borough.
</item 2>

<item 3>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 3>

<item 4>
Firm Biz
"Firm Biz" is the first single by the Hip hop supergroup The Firm from their singular collaborative LP "The Album".

 The song was produced by L.E.S, who based the song's track on a sample of Teena Marie's 1981 hit "Square Biz".

 "Firm Biz" also features a chorus performed by former En Vogue singer Dawn Robinson, reworked from the "Square Biz" chorus.

 AZ raps the first verse of the song, Nas the second, and Foxy Brown the third and final verse.

 The song never reached any US chart positions, but was a UK Top 20 hit in 1997.

 A remix of the song was released, featuring a verse from Half-A-Mill and a chorus by Mary J. Blige.

 The word "feds" is censored in the explicit version, in verse 2, performed by Nas, when he says "Never that though Black .4-4's for feds".
</item 4>

<item 5>
Afrodiziak
Afrodiziak was a British singing group composed of Caron Wheeler, Claudia Fontaine, and later Naomi Thompson, that was active in the 1980s.

 As a duo, Wheeler and Fontaine were best known for performing backing vocals on The Jam's final single "Beat Surrender" in 1982 (with whom they also performed
on their final tour) and Elvis Costello's 1983 album "Punch the Clock", especially its single, the international hit "Everyday I Write the Book".

 After the addition of a third member, Naomi Thompson, they went on to sing for acts such as Heaven 17 and Howard Jones.

 Afrodiziak performed backing vocals on the hit single Free Nelson Mandela, including the a cappella intro, staging it at The Tube (Channel4) in March 1984.

 Heaven 17's 1984 album, "How Men Are", featured them prominently, especially on the singles "Sunset Now" and "And That's No Lie".
</item 5>

<item 6>
The Studdogs
The band was signed by Orange Recordings in Los Angeles and toured all over the country, sharing bills with the Demolition Doll Rods, Bob Log III, The
Fleshtones, and Immortal Lee County Killers and a one-time show with the Suicide Girls Burlesque Tour in Orlando.

 While in the Studdogs, Rich Evans began promoting concerts under the tag "Mutiny Productions".

 He now heads the independent "Florida's Dying" label, promoting and releasing material from the Florida-underground music scene.

 Kyle Justin joined the band on drums in early 2002 to replace Jason, who was moving to Texas.

 Kyle vacated his position as drummer in 2003 to pursue a music career in Los Angeles.

 Eric Gebhardt left the band in 2005 to pursue a solo career under the alias Red Mouth.
</item 6>

<item 7>
Go Too
Go Too (1977) is Go's third album.

 Go was founded by Stomu Yamashta, Steve Winwood and Michael Shrieve.

 For this album, Jess Roden replaced Steve Winwood (who had left the group).

 The style of the music became modified accordingly.

 In addition, Linda Lewis was hired as a singer.

 Together with Paul Jackson, Jr. and the orchestra of Martyn Ford the album unified various soundscapes.
</item 7>

<item 8>
The Foundation (2008), Zac Brown Band’s major-label debut, sold 3.4 million US copies by 2015, earned Grammy and ACM nominations, and won the band a Best New
Artist Grammy. Tevin Campbell’s Babyface-produced “Can We Talk” reached Hot 100 #9, topped the R&B chart for three weeks, went gold, and won a Soul Train award.
John Cena’s 2005 album introduced his entrance theme; Bow Wow’s “Fresh Azim
</item 8>

<item 9>
South Liverpool F.C.
South Liverpool Football Club is a football club based in Liverpool, England, founded as a phoenix club of a club of the same name.

 They are currently members of the West Cheshire League Division One and play at Jericho Lane in Otterspool.

 The club's colours are white shirts, black shorts and red socks.
</item 9>

<item 10>
The entries profile rock, punk, and metal albums, bands, and musicians. Fuel’s *Puppet Strings* (2014) reunited singer Brett Scallions but featured none of the
prior album’s recording personnel. Jizzy Pearl sang on Quiet Riot’s *10* and L.A. Guns’ *Shrinking Violet*. Other subjects include J. Geils Band, Green Day side
projects and collaborators, Glassjaw and Daryl Palumbo, Clearview 77, Sons of Abraham,
</item 10>

<item 11>
Grow Some Funk of Your Own
"Grow Some Funk of Your Own" is a song by Elton John.

 It was released as a single in 1976 and comes from his album "Rock of the Westies".

 It shared its A-side status with "I Feel Like a Bullet (In the Gun of Robert Ford)".

 The song is considered to be one of John's heavier rock songs.

 The song went to #14 on the "Billboard" Hot 100, but in Britain broke a five-year run of successful singles by failing to reach the Top 50 despite extensive
radio play.

 Although the singles chart listed only "Funk" and not "Bullet", the latter song was given equal billing in later "Billboard" singles chart books.
</item 11>

<item 12>
The Happenings
The Happenings are a pop music group that originated in the 1960s.

 Members of the original group, created in the spring of 1961 and initially called "The Four Grads" because all had just graduated from high school in Paterson,
New Jersey, were Bob Miranda, David Libert, Tom Giuliano, and Ralph DiVito.

 In 1968 DiVito was replaced by Bernie LaPorta and Lenny Conforti also joined to play drums in the touring band.

 Both LaPorta and Conforti took a hiatus from the northern New Jersey band, The Emerald Experience, to play and tour with The Happenings.

 That lineup performed mostly at colleges and universities until 1970, when Libert left the band to manage other groups, including George Clinton and
Parliament-Funkadelic, Living Colour, Brian Auger, Vanilla Fudge, The Runaways (Cherie Currie, Joan Jett, Lita Ford), Mother's Finest, Alice Cooper and Evelyn
"Champagne" King.
</item 12>

<item 13>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 13>

<item 14>
Elton John
He has also composed music, produced records, and has occasionally acted in films.

 John owned Watford Football Club from 1976 to 1987, and 1997 to 2002.

 He is an honorary Life President of the club, and in 2014 had a stand named after him at the club's home stadium.
</item 14>

<item 15>
Knitting Factory Records
Knitting Factory Records is an independent American music label that is notable for promoting a variety of artists, including the music of deceased Nigerian
political activist Fela Kuti.

 The label promotes a variety of music artists including Ages and Ages, Ash Black Bufflo, Cuong Vu, Graham Haynes, Femi Kuti, Gary Lucas, Lumerians, Thomas
Chapin, Patrolled By Radar, Joe Morris, Rachid Taha, Seun Kuti, and Shilpa Ray and her Happy Hookers.
</item 15>

<item 16>
The Flowers of Romance (band)
The Flowers of Romance were an early punk band, formed in mid-1976 by Jo Faull and Sarah Hall.

 The band never played live or released any recordings, and, like London SS and Masters of the Backside, are more famed for the number of band members that
later became well known, including: Sid Vicious of the Sex Pistols, Keith Levene (an early member of The Clash and later of Public Image Ltd) and Palmolive and
Viv Albertine, who went on to play in The Slits.

 Despite never playing live, they were interviewed by a fanzine named "SKUM", in which Sid Vicious proclaimed "I'll just be the yob that I am now".
</item 16>

<item 17>
A Boy in a Man's World
A Boy in a Man's World is the second studio album by Mucky Pup.

 The album was recorded at Nevessa Productions and released in 1989 through Torrid Records and Roadrunner Records.

 The album features a re-recorded version of "U-Stink-But-I-♥-U," which the band had previously won a Bloom County songwriting contest with.

 The band would also shoot their first music video for this song.

 The album also features "Batman", a song based on an urban legend that also contains a snippet of the title theme to the 1966 "Batman" TV.
</item 17>

<item 18>
Blitz Kids
The Blitz Kids were a group of young people who frequented the weekly Blitz club-night in Covent Garden, London in 1979-80, and are credited with launching the
New Romantic subcultural movement.

 It was Andrew Czezowski (Ex manager of The Damned) and Susan Carrington who went on to start The Roxy club with Barry Jones that introduced Steve Strange and
Rusty Egan to the Blitz in Covent Garden, which started the New Romantic Movement.

 Among the many attendees were Rusty Egan, Steve Strange, Boy George, Marilyn, Alice Temple, Perri Lister, Princess Julia, Philip Sallon, Carl Teper and Martin
Degville (later to be the frontman of Tony James' Sigue Sigue Sputnik).

 Crucially, the club lay between two art colleges (St Martin's School and Central School) and became a testbed for student fashion designers who set London
ablaze during the 1980s.
</item 18>

<item 19>
The Cult’s *High Octane Cult* compiled its singles but was issued without the band, whose members criticized its artwork and presentation. Smashing Pumpkins’
*The Aeroplane Flies High* (1996) was a successful five-disc, platinum box set; *Zeitgeist* (2007), their first post-reunion album, earned Gold despite mixed
reviews. Billy Corgan is the band’s enduring leader; drummer Jimmy Chamberlin departed in 2009 and returned in
</item 19>

<item 20>
Afrodiziak
In 1984 and 1985 they performed on Madness's albums "Keep Moving" and "Mad Not Mad" respectively, also appearing in the video for the Madness single "Sweetest
Girl".

 Also in 1985, they performed backing vocals on the first two songs on Howard Jones' second album, "Dream Into Action", both of which ("Things Can Only Get
Better" and "Life in One Day") became worldwide hit singles; later that year, they went on tour as part of Jones' band.

 Other acts the group sang backup for include Japan, Ian Gillan, Aztec Camera, Maxi Priest, Aswad, Sam Brown, and Julia Fordham.

 Besides "The Tube", Afrodiziak also appeared on "Top of the Pops", "The Old Grey Whistle Test", "Solid Gold", and "American Bandstand".

 They performed live at the Montreux Jazz Festival, Live Aid Japan, Red Nose Day of Charity, and the first Free Nelson Mandela Concert.
</item 20>
=== END ITEM id=40989f7e732be71f ===

=== ITEM id=0556214bc3e7f545 ===
Gold sentences and facts:
Sentence 0: Spektor wrote and recorded the main title theme song , `` You 've Got Time '' , for the Netflix Original series Orange Is the New Black , which premiered in July 2013 . It was nominated in the Best Song Written for Visual Media category at the 56th Annual Grammy Awards .
  Fact 0.0: Spektor wrote the main title theme song 'You've Got Time' for the Netflix Original series Orange Is the New Black.
  Fact 0.1: Spektor recorded the main title theme song 'You've Got Time' for the Netflix Original series Orange Is the New Black.
  Fact 0.2: Orange Is the New Black premiered in July 2013.
  Fact 0.3: 'You've Got Time' was nominated in the Best Song Written for Visual Media category at the 56th Annual Grammy Awards.
Sentence 1: Regina wrote and recorded `` You 've Got Time '' to be the theme song for the Netflix Original Series Orange is the New Black which premiered in 2013 . Spektor was approached by the show 's creator , Jenji Kohan , to create the opening number .
  Fact 1.0: Regina wrote 'You've Got Time' to be the theme song for the Netflix Original Series Orange is the New Black.
  Fact 1.1: Regina recorded 'You've Got Time' to be the theme song for the Netflix Original Series Orange is the New Black.
  Fact 1.2: Orange is the New Black premiered in 2013.
  Fact 1.3: Spektor was approached by the show's creator, Jenji Kohan, to create the opening number.

Retrieved items:
<item 1>
Regina Spektor
Slash Film . 2007 - 10 - 03 . Jump up ^ `` Music from the hit series , Weeds '' . Showtime . Archived from the original on 2009 - 10 - 02 . Jump up ^ `` How
Regina Spektor Wrote The `` Orange Is The New Black '' Theme Song `` . BuzzFeed . Jump up ^ `` Regina Spektor - Begin to Hope - New York Magazine Music Review
'' . Nymag.com. 2006 - 06 - 12 . Retrieved 2015 - 08 - 24 . Jump up ^ Caspar Llewellyn Smith . `` Regina Spektor : ' Art comes from a different place ' '' . the
Guardian . Retrieved 23 August 2015 . Jump up ^ `` Regina Spektor '' . Facebook . Jump up ^ Michaud , Sarah ( April 1 , 2014 ) . `` Regina Spektor welcomes a
son '' . People . Retrieved April 2 , 2014 . Jump up ^ `` Regina Spektor : ' I See My Family ... In Everybody ' '' . NPR.
</item 1>

<item 2>
Crazy Eyes (character)
Jump up ^ Schaefer , Megan ( June 3 , 2014 ) . `` ' Orange Is The New Black ' Season 1 Recap : Everything To Know Before The Season 2 Premiere '' .
International Business Times . Retrieved September 6 , 2014 . Jump up ^ Foster , Lewis ( June 19 , 2014 ) . `` Visual Summary : Orange Is The New Black Season 1
'' . Paste . Retrieved September 6 , 2014 . Jump up ^ O'Sullivan , Erin ( August 14 , 2013 ) . `` Orange Is The New Black : Uzo Aduba ( Suzanne Warren )
Promoted To Series Regular '' . Access Hollywood . Retrieved September 6 , 2014 . Jump up ^ Henderson , Danielle ( August 16 , 2013 ) . `` Orange Is the New
Black Episode Nine Recap : We Finally Experience the SHU '' . Vulture . Retrieved September 6 , 2014 . Jump up ^ `` Orange is the New Black Season 1 Episode 9 :
F * cksgiving : Episode Cast & Crew '' . TV.com .
</item 2>

<item 3>
Crazy Eyes (character)
Deadline.com . Retrieved September 5 , 2014 . Jump up ^ Kohan , Jenji ( writer / creator ) ; Herrmann , Tara ( producer ) ; Burley , Mark ( producer ) ( May 13
, 2014 ) . Orange Is the New Black : Season 1 -- `` I Was n't Ready '' audio commentary ( Blu - ray ) . Lionsgate . Event occurs at 37 : 00 -- 37 : 30 . Jump up
^ `` Uzo Aduba '' . Internet Movie Database . Retrieved June 12 , 2015 . Jump up ^ `` Orange is the New Black Season 2 Episode 3 : Hugs Can Be Deceiving '' .
TV.com . Retrieved September 5 , 2014 . Jump up ^ Potts , Kimberly ( June 18 , 2014 ) . `` The 10 Best ' Orange Is the New Black ' Character Backstories '' .
Yahoo ! TV . Retrieved September 5 , 2014 . Jump up ^ White , Chelsea F.C. ( October 2 , 2013 ) . `` Spot the difference !
</item 3>

<item 4>
Crazy Eyes (character)
`` Orange Is the New Black Reveals Crazy Eyes ' Tragic Crime '' . ENews . Retrieved 18 September 2017 . Jump up ^ Meltzer , Tom ( December 17 , 2013 ) . `` The
best TV of 2013 : No 6 -- Orange is the New Black ( Netflix ) : The US prison drama -- Netflix 's most - watched show of the year -- is a binge - watcher 's
dream : moreish and full of surprises '' . The Guardian . Retrieved October 5 , 2014 . Jump up ^ Jancelewicz , Chris ( July 3 , 2014 ) . `` Orange Is The New
Black Review : Time Behind Bars Should n't Be This Fun '' . The Huffington Post Canada . Retrieved October 6 , 2014 . Jump up ^ `` Primetime Emmy Awards 2014 :
The winners list '' . CNN . August 26 , 2014 . Retrieved September 4 , 2014 . Jump up ^ `` The International Press Academy Announces Nominations For The 18th
Annual Satellite Awards '' . PR Newswire .
</item 4>

<item 5>
NBC Sunday Night Football
Singer Pink sang the theme song for the broadcast in 2006 , a reworking of the Joan Jett song `` I Hate Myself for Loving You '' retitled `` Waiting All Day for
Sunday Night '' . Several alternative versions were used throughout the season , substituting different lyrics when appropriate ( such as `` Waiting All Year
For Opening Night '' ) . In 2007 , country singer Faith Hill replaced Pink as the singer of the opening theme , and a new arrangement of the Joan Jett song
coincided with her debut . The Faith Hill intro , in particular , was not without criticism and parody . The intro was lampooned in the October 9 , 2010 episode
of Saturday Night Live , with host Jane Lynch as Hill ( with Jason Sudeikis as Al Michaels and Bill Hader as Cris Collinsworth ) . In the 30 Rock episode ``
Season 4 '' , the character of Jenna Maroney ( Jane Krakowski ) sings what appears to be an allusion to the Faith Hill intro for NBC 's fictional Tennis Night
in America program .
</item 5>

<item 6>
Crazy Eyes (character)
TV.com . Retrieved September 6 , 2014 . Jump up ^ Reed , Alex ( July 22 , 2014 ) . `` ' Orange Is the New Black ' Star Uzo Aduba on ' Crazy Eyes ' : ' People
Underestimate Her ' ( Video ) '' . The Wrap . Retrieved September 6 , 2014 . Jump up ^ Surette , Tim . `` Orange Is the New Black Season 2 Review , Part 2 (
Episodes 7 - 13 ) : Fight the Power '' . TV.com . Retrieved September 6 , 2014 . Jump up ^ Surette , Tim . `` Orange Is the New Black Season 2 Review , Part 1 (
Episodes 1 -- 6 ) : Conflict Over Community '' . TV.com . Retrieved September 6 , 2014 . Jump up ^
http://www.bustle.com/articles/90452-who-is-crazy-eyes-love-interest-on-orange-is-the-new-black-emily-althaus-character-has Jump up ^ Harnick , Chris ( June 18
, 2016 ) .
</item 6>

<item 7>
Crazy Eyes (character)
( October 2 , 2013 ) . `` Spot the difference ! Orange Is The New Black star Taylor Schilling brings the real Piper Chapman as her red carpet date '' . Daily
Mail . Retrieved October 4 , 2014 . Jump up ^ Fitzgerald , Sean ( June 23 , 2014 ) . `` ' Orange is the New Black ' : Meet Crazy Eyes '' . Toronto Sun .
Retrieved October 23 , 2014 . Jump up ^ Leopold , Todd ( June 6 , 2014 ) . `` ' Orange is the New Black ' : Five things to expect from season 2 '' . CNN .
Retrieved September 6 , 2014 . Jump up ^ Hooton , Christopher ( June 4 , 2014 ) . `` Orange Is The New Black : Season 1 recap ahead of the new episodes '' . The
Independent . Retrieved September 6 , 2014 . Jump up ^ Schaefer , Megan ( June 3 , 2014 ) .
</item 7>

<item 8>
Regina Spektor
Her world tour in support of What We Saw from the Cheap Seats included a performance in Moscow ; Spektor had not yet returned since fleeing with her family in
1989 . In 2012 , Spektor was christened an official `` Steinway Artist '' ; she plays Steinway & Sons pianos almost exclusively . Spektor wrote and recorded the
main title theme song , `` You 've Got Time '' , for the Netflix Original series Orange Is the New Black , which premiered in July 2013 . It was nominated in
the Best Song Written for Visual Media category at the 56th Annual Grammy Awards . 2016 -- present : Remember Us to Life ( edit ) Spektor announced her seventh
album , Remember Us to Life on July 21 , 2016 through her email newsletter . The album was released on September 30 , 2016 . The first single , `` Bleeding
Heart '' , was released July 22 , 2016 . The follow - up single , `` Small Bill $ '' , was released August 11 , 2016 .
</item 8>

<item 9>
Regina Spektor
The title of the song `` Do n't Leave Me ( Ne Me Quitte Pas ) '' and the cover of What We Saw from the Cheap Seats was featured on the display of the 5th
generation iPod Touch in promotional content from Apple in late 2012 . `` Do n't Leave Me ( Ne Me Quitte Pas ) '' was used at the end of the episode `` Five
Miles From Yetzer Hara '' from the eighth season of Weeds . The Consequence of Sound website takes its name from the Spektor song , `` Consequence of Sounds ''
. `` All the Rowboats '' was featured on The CW 's Ringer in March 2012 . The song `` Your Honor '' was used in the Season 2 premiere of HBO 's series Girls on
January 13 , 2013 , and the song `` Laughing With '' was featured on BBC drama The Crash in March 2013 as well as in HBO 's The Leftovers in November 2015 .
Regina wrote and recorded `` You 've Got Time '' to be the theme song for the Netflix Original Series Orange is the New Black which premiered in 2013 .
</item 9>

<item 10>
Crazy Eyes (character)
September 17 , 2017 . Retrieved September 20 , 2017 . ( hide ) Orange Is the New Black Characters Piper Chapman Alex Vause Crazy Eyes Nicky Nichols Tiffany
Doggett Lorna Morello Miss Rosa Poussey Washington Seasons `` Lesbian Request Denied '' 5 Related Piper Kerman Orange Is the New Black : My Year in a Women 's
Prison `` You 've Got Time '' Retrieved from `` https://en.wikipedia.org/w/index.php?title=Crazy_Eyes_(character)&oldid=814872296 '' Categories : Orange Is the
New Black characters Fictional adoptees Fictional African - American people Fictional characters introduced in 2013 Fictional criminals Fictional lesbians
Fictional prison escapees Fictional writers Fictional LGBT characters in television Fictional inmates in American federal prisons Hidden categories : Use mdy
dates from September 2016 Articles needing additional references from June 2017 All articles needing additional references Talk Contents About Wikipedia Türkçe
Edit links This page was last edited on 11 December 2017 , at 12 : 19 . About Wikipedia
</item 10>
=== END ITEM id=0556214bc3e7f545 ===
