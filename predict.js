// ═══════════════════════════════════════════════════════════════════════════
// WORD PREDICTION — completes the word being signed and suggests the next one.
// Runs fully offline. Words earlier in WORDS rank higher (rough frequency order).
// ═══════════════════════════════════════════════════════════════════════════
(function () {
  const WORDS = `
i you the a to and is it my me we he she they am are was be have do not no yes
what how why where when who which this that there here can will would could should
want need like love know think go come get make see look help please thank thanks
hello hi bye goodbye good morning night evening afternoon day today tomorrow yesterday
name friend family mother father mom dad brother sister son daughter baby child children
home school work food water eat drink sleep play happy sad sorry okay fine well very
your our their his her its us them him with for from in on at by of about up down
again more less much many some any all one two three four five six seven eight nine ten
time now later soon before after always never sometimes often just only also too so
because but or if then than favourite favorite feel feeling hungry thirsty tired sick
hurt pain doctor hospital medicine bathroom toilet help understand learn teach study
read write speak say tell ask answer call wait stop start finish open close give take
buy pay money price cost shop market store want wanted going doing done did had has
new old big small little long short hot cold warm cool fast slow easy hard happy angry
excited scared afraid nervous bored proud lonely calm worried surprised confused
apple application apply appointment appreciate approve april app apartment appear
banana mango orange grape grapes pineapple watermelon strawberry cherry lemon fruit
rice bread milk tea coffee juice sugar salt egg eggs chicken fish meat vegetable
vegetables potato tomato onion carrot cake chocolate biscuit pizza burger sandwich
breakfast lunch dinner snack meal sweet spicy delicious tasty
red blue green yellow black white pink purple brown grey gray colour color gold silver
dog cat cow horse bird lion tiger elephant monkey rabbit snake fish duck sheep goat
pig bear deer camel mouse animal animals pet
mother grandmother grandfather grandma grandpa uncle aunt cousin husband wife parents
nephew niece
cricket football soccer basketball tennis badminton hockey volleyball swimming running
game match team player sport sports win lose score
left right straight up down north south east west near far front back behind inside
outside above below between next
house room kitchen bed door window car bus train station airport road street city
village country india park garden temple church mosque library office bank restaurant
hotel market mall cinema beach river mountain
monday tuesday wednesday thursday friday saturday sunday week weekend month year
january february march april may june july august september october november december
morning noon evening hour minute second clock birthday holiday festival party
first last next zero hundred thousand number numbers
welcome nice meet pleased fine great awesome wonderful beautiful pretty cute amazing
please excuse pardon congratulations sorry welcome
mobile phone computer laptop internet email message video picture photo camera
television music song dance movie book books pen pencil paper bag box key
clothes shirt shoes dress hat
sign language deaf hear hearing listen watch show point
person people man woman boy girl teacher student class lesson exam test question
answer problem idea word words sentence letter letters alphabet
able about above accept across act action active activity actually add address adult
advice afraid against age ago agree air alone along already although amount animal
another anyone anything anyway around arrive art as away bad ball base basic be
beautiful became become been began begin behind believe best better between bill
birth bit black blood board body born both break bring build busy call came care
careful carry case catch cause centre center certain chair chance change cheap check
choose clean clear climb clothes club coat collect college come common company
complete computer condition contact continue control cook cookie copy corner correct
could count couple course cover create cross cry cup cut daily damage dance danger
dark date dead dear decide deep degree describe design detail die different difficult
dinner direction dirty discover discuss dish doctor does dollar draw dream drive drop
dry during each early earth eat edge education effect either electric else empty end
energy enjoy enough enter environment especially even event ever every everyone
everything exactly example exercise expect experience explain eye eyes face fact fall
false famous far farm fat fear feel few field fight fill film final find fine finger
fire floor flower fly follow foot force forget forgive form forward free fresh fridge
full fun funny future garden general get gift glad glass go god gone government grade
ground group grow guess guest guitar hair half hand hands happen hate head health heart
heavy hello high hill history hold hole hope horse hospital hot hour however hug human
hundred hurry ice ill imagine important information instead interest interesting
invite island job join joke journey jump keep kid kind king kiss knee knife lady lake
land language large late laugh law lazy lead leave leg less let life light line lip
list live local lock look lose loud low lucky machine main make mark marry matter mean
measure meet member memory middle mind miss mistake modern moment money moon most move
must nature near necessary neck need neighbour neighbor never news newspaper nobody
noise none nose note nothing notice number nurse ocean offer office oil once open
opinion order other outside own page paint pair paper parent part partner pass past
patient peace pen perfect perhaps period permission phone pick piece place plan plant
plate play pleasure pocket police polite poor popular possible pour power practice
prepare present pretty prince print private prize probably produce program project
promise protect proud public pull push put queen quick quickly quiet quite race rain
raise reach ready real really reason receive recent remember repeat reply rest result
return rich ride ring rise risk river road rock roof rule run safe same save scene sea
season seat second secret see seem sell send sense serious serve set several shall
share sharp shop short shout shower shy side sign silly simple since sing single sit
size skin sky smell smile smoke snow soap sock soft soldier solve someone something
somewhere song soon sound space speak special speed spell spend spring square stand
star stay step still stone story strange stranger strong student stupid subject
success suddenly suggest summer sun support sure surprise sweet swim system table
talk tall taste taxi tear teeth telephone temperature terrible test thick thin thing
things think thought through throw ticket tidy tie tight together tomorrow tonight
tooth top total touch tour towel town toy traffic travel tree trip trouble true trust
truth try turn type ugly umbrella under uniform until upon upset use useful usual
usually vacation value various visit voice wake walk wall wallet want war wash waste
weather wedding weight while whole wide wild win wind winter wish without wonder wood
world worry worse worst write wrong yard young yourself zone
`.trim().split(/\s+/);

  // Likely next words after a given word (shown first after a space).
  const NEXT = {
    '':        ['i', 'hello', 'my', 'thank', 'what', 'how', 'please', 'can'],
    i:         ['am', 'want', 'need', 'love', 'like', 'have', 'feel', 'can'],
    my:        ['name', 'favourite', 'friend', 'family', 'mother', 'father', 'home', 'school'],
    your:      ['name', 'favourite', 'friend', 'family', 'phone', 'home'],
    thank:     ['you'],
    thanks:    ['for', 'a', 'so'],
    how:       ['are', 'is', 'much', 'many', 'do', 'old'],
    what:      ['is', 'are', 'do', 'time', 'happened', 'your'],
    where:     ['is', 'are', 'do', 'can'],
    who:       ['is', 'are'],
    why:       ['are', 'is', 'do', 'not'],
    when:      ['is', 'are', 'do', 'will'],
    are:       ['you', 'we', 'they', 'not'],
    is:        ['it', 'this', 'that', 'my', 'your', 'the'],
    am:        ['happy', 'fine', 'hungry', 'tired', 'going', 'not', 'sorry'],
    you:       ['are', 'can', 'want', 'like', 'know', 'please'],
    can:       ['you', 'i', 'we', 'help'],
    please:    ['help', 'come', 'wait', 'give', 'call', 'repeat'],
    want:      ['to', 'water', 'food', 'help', 'go'],
    need:      ['help', 'water', 'food', 'to', 'a', 'doctor'],
    to:        ['go', 'eat', 'drink', 'the', 'see', 'meet', 'help'],
    good:      ['morning', 'night', 'evening', 'afternoon', 'job', 'luck'],
    nice:      ['to', 'day', 'work'],
    see:       ['you'],
    love:      ['you', 'it', 'my'],
    favourite: ['colour', 'food', 'sport', 'animal', 'song', 'movie', 'game'],
    favorite:  ['color', 'food', 'sport', 'animal', 'song', 'movie', 'game'],
    happy:     ['birthday', 'new'],
    go:        ['home', 'to', 'out', 'now'],
    going:     ['to', 'home'],
    the:       ['bathroom', 'doctor', 'hospital', 'school', 'market', 'time'],
    feel:      ['happy', 'sad', 'sick', 'tired', 'good', 'better'],
    let:       ['us', 'me'],
    excuse:    ['me'],
    very:      ['good', 'much', 'happy', 'sad', 'nice'],
  };

  const RANK = new Map();
  WORDS.forEach((w, i) => { if (!RANK.has(w)) RANK.set(w, i); });
  const VOCAB = [...RANK.keys()];

  const LEARN_KEY = 'mp_learned_words';
  let learned = {};
  try { learned = JSON.parse(localStorage.getItem(LEARN_KEY)) || {}; } catch (e) {}

  function score(word, prev) {
    let s = RANK.has(word) ? RANK.get(word) : 5000;          // lower is better
    if ((NEXT[prev] || []).includes(word)) s -= 3000;          // fits after previous word
    s -= (learned[word] || 0) * 400;                           // picked before
    return s;
  }

  // Edit distance ≤ 1 check (substitution, insertion or deletion) — tolerates
  // one misrecognised letter, e.g. "APOLE" → "APPLE".
  function withinOne(a, b) {
    if (Math.abs(a.length - b.length) > 1) return false;
    let i = 0, j = 0, edits = 0;
    while (i < a.length && j < b.length) {
      if (a[i] === b[j]) { i++; j++; continue; }
      if (++edits > 1) return false;
      if (a.length > b.length) i++;
      else if (a.length < b.length) j++;
      else { i++; j++; }
    }
    return edits + (a.length - i) + (b.length - j) <= 1;
  }

  // Returns up to `max` lowercase suggestions for the current sentence.
  function suggest(sentence, max = 4) {
    const text   = sentence.toLowerCase();
    const tokens = text.split(/\s+/).filter(Boolean);
    const typing = text.length > 0 && !/\s$/.test(text);
    const partial = typing ? tokens.pop() : '';
    const prev    = tokens.length ? tokens[tokens.length - 1] : '';
    const pool    = [...new Set([...Object.keys(learned), ...VOCAB])];

    if (!partial) {
      const list = NEXT[prev] || (prev ? [] : NEXT['']);
      return list.slice(0, max);
    }

    const byScore = (a, b) => score(a, prev) - score(b, prev);
    let hits = pool.filter(w => w.startsWith(partial) && w !== partial).sort(byScore);
    if (hits.length < max && partial.length >= 4) {
      const fuzzy = pool.filter(w => !hits.includes(w) && w !== partial &&
        w.length >= partial.length &&
        (withinOne(partial, w.slice(0, partial.length)) || withinOne(partial, w)));
      hits = hits.concat(fuzzy.sort(byScore));
    }
    return hits.slice(0, max);
  }

  function learn(word) {
    learned[word] = (learned[word] || 0) + 1;
    try { localStorage.setItem(LEARN_KEY, JSON.stringify(learned)); } catch (e) {}
  }

  window.WordPredictor = { suggest, learn };
})();
